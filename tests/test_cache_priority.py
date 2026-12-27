# -*- coding: utf-8 -*-
#
# This file is part of the modbus-proxy project
#
# Distributed under the GPLv3 license. See LICENSE for more info.

"""Tests for the cache, client priorities and the handling of a device
which answers late, not at all or with a broken frame."""

import time
import asyncio

import pytest
import pytest_asyncio

from modbus_proxy import ModBus, PriorityLock, parse_networks, parse_priority


def read_request(tid, address=1, count=2, unit=1, function=3):
    pdu = bytes([unit, function]) + address.to_bytes(2, "big")
    pdu += count.to_bytes(2, "big")
    return tid.to_bytes(2, "big") + b"\x00\x00\x00\x06" + pdu


def write_request(tid, address=1, value=7, unit=1):
    pdu = bytes([unit, 6]) + address.to_bytes(2, "big") + value.to_bytes(2, "big")
    return tid.to_bytes(2, "big") + b"\x00\x00\x00\x06" + pdu


class Device:
    """A modbus device which counts what it is asked.

    Every read is answered with a running number, so that two replies
    with the same payload must come from the same device request.
    """

    def __init__(self):
        self.requests = []
        self.delay = 0
        self.delays = []
        self.connections = 0
        self.bad_exception_length = False
        self.silent = False
        self.exception = False
        self.stale_first = False
        self.server = None

    async def handle(self, reader, writer):
        self.connections += 1
        try:
            while True:
                data = await reader.readexactly(6)
                data += await reader.readexactly(int.from_bytes(data[4:6], "big"))
                self.requests.append(data)
                if self.silent:
                    continue
                if self.delay:
                    await asyncio.sleep(self.delay)
                if self.delays:
                    await asyncio.sleep(self.delays.pop(0))
                unit, function = data[6], data[7]
                if self.exception:
                    pdu = bytes([unit, function | 0x80, 2])
                elif function == 6:
                    pdu = data[6:]
                else:
                    count = int.from_bytes(data[10:12], "big")
                    number = len(self.requests).to_bytes(2, "big")
                    pdu = bytes([unit, function, 2 * count]) + count * number
                if self.stale_first:
                    # a late reply to some earlier request arrives first
                    writer.write(b"\xee\xee\x00\x00\x00\x03" + bytes([unit, 0x83, 6]))
                size = len(pdu)
                if self.bad_exception_length:
                    size += 1
                writer.write(data[:4] + size.to_bytes(2, "big") + pdu)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    @property
    def reads(self):
        return [r for r in self.requests if r[7] in (1, 2, 3, 4)]


@pytest_asyncio.fixture
async def device():
    device = Device()
    device.server = await asyncio.start_server(device.handle, host="127.0.0.1")
    device.address = device.server.sockets[0].getsockname()
    try:
        yield device
    finally:
        device.server.close()


@pytest_asyncio.fixture
async def bridge(device):
    bridges = []

    async def create(**config):
        modbus = {"url": "{}:{}".format(*device.address)}
        modbus.update(config.pop("modbus", {}))
        cfg = {"modbus": modbus, "listen": {"bind": "127.0.0.1:0"}}
        cfg.update(config)
        bridge = ModBus(cfg)
        await bridge.start()
        bridges.append(bridge)
        return bridge

    try:
        yield create
    finally:
        for bridge in bridges:
            await bridge.stop()


async def ask(bridge, *requests):
    reader, writer = await asyncio.open_connection(*bridge.address)
    try:
        replies = []
        for request in requests:
            writer.write(request)
            await writer.drain()
            header = await reader.readexactly(6)
            size = int.from_bytes(header[4:], "big")
            replies.append(header + await reader.readexactly(size))
        return replies
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.mark.asyncio
async def test_no_cache_by_default(device, bridge):
    proxy = await bridge()
    first, second = await ask(proxy, read_request(1), read_request(2))
    assert len(device.reads) == 2
    assert first[6:] != second[6:]


@pytest.mark.asyncio
async def test_cache_answers_repeated_read(device, bridge):
    proxy = await bridge(cache_ttl=30)
    first, second = await ask(proxy, read_request(1), read_request(2))
    assert len(device.reads) == 1
    # same payload, but each client gets its own transaction id back
    assert first[2:] == second[2:]
    assert first[:2] == b"\x00\x01"
    assert second[:2] == b"\x00\x02"
    # another register is another question
    await ask(proxy, read_request(3, address=50))
    assert len(device.reads) == 2


@pytest.mark.asyncio
async def test_cache_expires(device, bridge):
    proxy = await bridge(cache_ttl=0.05)
    await ask(proxy, read_request(1))
    await asyncio.sleep(0.1)
    await ask(proxy, read_request(2))
    assert len(device.reads) == 2


@pytest.mark.asyncio
async def test_write_empties_cache(device, bridge):
    proxy = await bridge(cache_ttl=30)
    await ask(proxy, read_request(1), write_request(2), read_request(3))
    assert len(device.reads) == 2
    # a write to another unit leaves this unit's values alone
    await ask(proxy, write_request(4, unit=9), read_request(5))
    assert len(device.reads) == 2


@pytest.mark.asyncio
async def test_exception_reply_is_not_cached(device, bridge):
    proxy = await bridge(cache_ttl=30)
    device.exception = True
    (reply,) = await ask(proxy, read_request(1))
    assert reply[7] == 0x83
    device.exception = False
    (reply,) = await ask(proxy, read_request(2))
    assert reply[7] == 3
    assert len(device.reads) == 2


@pytest.mark.asyncio
async def test_identical_reads_at_the_same_time_share_one_request(device, bridge):
    proxy = await bridge(cache_ttl=30)
    device.delay = 0.1
    replies = await asyncio.gather(
        ask(proxy, read_request(1)),
        ask(proxy, read_request(2)),
        ask(proxy, read_request(3)),
    )
    assert len(device.reads) == 1
    assert len({reply[0][2:] for reply in replies}) == 1


@pytest.mark.asyncio
async def test_client_settings(device, bridge):
    proxy = await bridge(
        cache_ttl=30,
        clients={
            "192.168.1.10": {"cache_ttl": 0, "priority": "high"},
            "192.168.1.20": {"priority": "low"},
            "192.168.1.30": {"cache_ttl": 5, "priority": 7},
        },
    )
    assert proxy.client_settings("192.168.1.10") == (0, 0)
    assert proxy.client_settings("192.168.1.20") == (30, 2)
    assert proxy.client_settings("192.168.1.30") == (5, 7)
    assert proxy.client_settings("192.168.1.99") == (30, 1)
    assert proxy.max_cache_ttl == 30


@pytest.mark.asyncio
async def test_client_without_cache_refreshes_it_for_the_others(device, bridge):
    proxy = await bridge(clients={"192.168.1.20": {"cache_ttl": 30}})
    await proxy.handle_request(read_request(1), cache_ttl=0)
    await proxy.handle_request(read_request(2), cache_ttl=0)
    assert len(device.reads) == 2
    reply = await proxy.handle_request(read_request(3), cache_ttl=30)
    assert len(device.reads) == 2
    assert reply[:2] == b"\x00\x03"
    # payload of the second, the latest, device reply
    assert reply[9:11] == b"\x00\x02"


def test_parse_priority():
    assert parse_priority(None) == 1
    assert parse_priority("high") == 0
    assert parse_priority(" Low ") == 2
    assert parse_priority(5) == 5
    with pytest.raises(ValueError):
        parse_priority("urgent")


@pytest.mark.asyncio
async def test_priority_lock_serves_high_priority_first():
    lock = PriorityLock()
    order = []

    async def worker(name, priority):
        async with lock.hold(priority):
            order.append(name)

    await lock.acquire()
    tasks = [
        asyncio.create_task(worker("low-1", 2)),
        asyncio.create_task(worker("normal-1", 1)),
        asyncio.create_task(worker("low-2", 2)),
        asyncio.create_task(worker("high", 0)),
        asyncio.create_task(worker("normal-2", 1)),
    ]
    await asyncio.sleep(0.01)
    lock.release()
    await asyncio.gather(*tasks)
    assert order == ["high", "normal-1", "normal-2", "low-1", "low-2"]
    assert not lock.locked()


@pytest.mark.asyncio
async def test_priority_lock_survives_cancelled_waiter():
    lock = PriorityLock()
    await lock.acquire()
    waiter = asyncio.create_task(lock.acquire(0))
    await asyncio.sleep(0.01)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    lock.release()
    assert not lock.locked()
    await asyncio.wait_for(lock.acquire(), 1)
    with pytest.raises(RuntimeError):
        lock.release()
        lock.release()


@pytest.mark.asyncio
async def test_high_priority_client_overtakes_waiting_ones(device, bridge):
    proxy = await bridge()
    device.delay = 0.05
    done = []

    async def request(name, tid, priority):
        await proxy.handle_request(read_request(tid, address=tid), 0, priority)
        done.append(name)

    tasks = [asyncio.create_task(request("first", 1, 2))]
    await asyncio.sleep(0.01)
    tasks.append(asyncio.create_task(request("low", 2, 2)))
    tasks.append(asyncio.create_task(request("normal", 3, 1)))
    tasks.append(asyncio.create_task(request("high", 4, 0)))
    await asyncio.gather(*tasks)
    assert done == ["first", "high", "normal", "low"]


@pytest.mark.asyncio
async def test_attempts(device, bridge):
    device.silent = True
    once = await bridge(modbus={"timeout": 0.1, "attempts": 1})
    start = time.monotonic()
    assert await once.write_read(read_request(1)) is None
    assert time.monotonic() - start < 0.19
    assert len(device.requests) == 1
    twice = await bridge(modbus={"timeout": 0.1})
    assert twice.attempts == 2
    assert await twice.write_read(read_request(2)) is None
    assert len(device.requests) == 3


@pytest.mark.asyncio
async def test_late_reply_is_discarded(device, bridge):
    proxy = await bridge()
    device.stale_first = True
    (reply,) = await ask(proxy, read_request(0x1234))
    assert reply[:2] == b"\x12\x34"
    assert reply[7] == 3
    assert proxy._stats["discarded"] == 1


@pytest.mark.asyncio
async def test_rewrite_transaction_id(device, bridge):
    proxy = await bridge(modbus={"rewrite_transaction_id": True})
    first, second = await ask(proxy, read_request(0x7777), read_request(0x7777, 9))
    # the device sees the proxy's own numbering
    assert [r[:2] for r in device.requests] == [b"\x00\x01", b"\x00\x02"]
    assert device.requests[0][2:] == read_request(0x7777)[2:]
    # the clients get their own transaction id back
    assert first[:2] == second[:2] == b"\x77\x77"


@pytest.mark.asyncio
async def test_transaction_id_untouched_by_default(device, bridge):
    proxy = await bridge()
    await ask(proxy, read_request(0x7777))
    assert device.requests == [read_request(0x7777)]


@pytest.mark.asyncio
async def test_timeout_closes_device_connection_by_default(device, bridge):
    proxy = await bridge(modbus={"timeout": 0.1})
    device.delays = [0.15]
    (reply,) = await ask(proxy, read_request(1))
    assert reply[7] == 3
    assert device.connections == 2


@pytest.mark.asyncio
async def test_timeout_can_keep_device_connection(device, bridge):
    proxy = await bridge(modbus={"timeout": 0.1, "timeouts_before_reconnect": 3})
    assert proxy.rewrite_transaction_id
    device.delays = [0.15]
    (reply,) = await ask(proxy, read_request(0x4242))
    # the late reply to the first try was dropped, the second try answered
    assert reply[:2] == b"\x42\x42"
    assert reply[7] == 3
    assert reply[9:11] == b"\x00\x02"
    assert device.connections == 1
    assert proxy._stats["discarded"] == 1
    # an answer in time starts the count again
    assert proxy._timeouts == 0


@pytest.mark.asyncio
async def test_reconnect_after_configured_number_of_timeouts(device, bridge):
    device.silent = True
    proxy = await bridge(modbus={"timeout": 0.05, "timeouts_before_reconnect": 2})
    assert await proxy.write_read(read_request(1), attempts=3) is None
    # tries 1 and 2 on the first connection, try 3 on a new one
    assert len(device.requests) == 3
    assert device.connections == 2


@pytest.mark.asyncio
async def test_reconnect_delay(device, bridge):
    device.silent = True
    proxy = await bridge(modbus={"timeout": 0.05, "reconnect_delay": 0.2})
    start = time.monotonic()
    assert await proxy.write_read(read_request(1)) is None
    assert time.monotonic() - start >= 0.3
    assert device.connections == 2


@pytest.mark.asyncio
async def test_request_delay(device, bridge):
    proxy = await bridge(modbus={"request_delay": 0.1})
    start = time.monotonic()
    await ask(proxy, read_request(1), read_request(2), read_request(3))
    assert time.monotonic() - start >= 0.2
    assert len(device.reads) == 3


@pytest.mark.asyncio
async def test_no_answer_closes_client_connection_by_default(device, bridge):
    device.silent = True
    proxy = await bridge(modbus={"timeout": 0.05, "attempts": 1})
    with pytest.raises(asyncio.IncompleteReadError):
        await ask(proxy, read_request(1))


@pytest.mark.asyncio
async def test_error_reply_keeps_client_connection(device, bridge):
    device.silent = True
    proxy = await bridge(modbus={"timeout": 0.05, "attempts": 1}, error_reply=True)
    first, second = await ask(proxy, read_request(0x0101), read_request(0x0202, 9))
    # exception "gateway target device failed to respond", own transaction id
    assert first == b"\x01\x01\x00\x00\x00\x03\x01\x83\x0b"
    assert second == b"\x02\x02\x00\x00\x00\x03\x01\x83\x0b"
    assert proxy._stats["errors"] == 2


@pytest.mark.asyncio
async def test_exception_reply_with_wrong_length(device, bridge):
    proxy = await bridge(modbus={"timeout": 0.5})
    device.exception = True
    device.bad_exception_length = True
    start = time.monotonic()
    first, second = await ask(proxy, read_request(1), read_request(2))
    # answered at once, with the length the protocol demands
    assert time.monotonic() - start < 0.4
    assert first == b"\x00\x01\x00\x00\x00\x03\x01\x83\x02"
    assert second == b"\x00\x02\x00\x00\x00\x03\x01\x83\x02"
    assert device.connections == 1


async def send_raw(bridge, data):
    """Send bytes and return what comes back until the proxy closes"""
    reader, writer = await asyncio.open_connection(*bridge.address)
    try:
        writer.write(data)
        await writer.drain()
        return await asyncio.wait_for(reader.read(), 2)
    except ConnectionError:
        # closed by the proxy before or while we were sending
        return b""
    finally:
        writer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    [
        b"GET / HTTP/1.1\r\nHost: plc\r\n\r\n",
        b"SSH-2.0-OpenSSH_9.2\r\n",
        b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03" + 40 * b"\x00",
        # modbus header, but the length field is impossible
        b"\x00\x01\x00\x00\x00\x00",
        b"\x00\x01\x00\x00\x00\x01\x01",
        b"\x00\x01\x00\x00\x01\x2c" + 300 * b"\x00",
    ],
)
async def test_what_is_not_modbus_never_reaches_the_device(device, bridge, data):
    proxy = await bridge(modbus={"timeout": 1})
    assert await send_raw(proxy, data) == b""
    assert device.connections == 0
    assert device.requests == []
    assert proxy._stats["rejected"] == 1
    # the proxy still serves modbus clients
    (reply,) = await ask(proxy, read_request(1))
    assert reply[:2] == b"\x00\x01"


@pytest.mark.asyncio
async def test_longest_modbus_request_passes(device, bridge):
    proxy = await bridge()
    data = bytes([1, 16]) + 251 * b"\x00"
    request = b"\x00\x09\x00\x00" + len(data).to_bytes(2, "big") + data
    assert len(data) == 253 and len(request) == 259
    await ask(proxy, request)
    assert device.requests == [request]
    assert proxy._stats["rejected"] == 0


def test_parse_networks():
    assert parse_networks(None) == []
    assert [str(n) for n in parse_networks("10.10.20.150")] == ["10.10.20.150/32"]
    networks = parse_networks(["10.10.20.150", "192.168.3.7/24", " fd00::/8 "])
    assert [str(n) for n in networks] == [
        "10.10.20.150/32",
        "192.168.3.0/24",
        "fd00::/8",
    ]
    with pytest.raises(ValueError):
        parse_networks(["plc1.acme.org"])


@pytest.mark.asyncio
async def test_everybody_may_connect_by_default(device, bridge):
    proxy = await bridge()
    assert proxy.allowed("203.0.113.9")
    await ask(proxy, read_request(1))
    assert len(device.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [["127.0.0.1"], ["10.1.2.3", "127.0.0.0/8"]])
async def test_allowed_client_is_served(device, bridge, allowed):
    proxy = await bridge(allowed_clients=allowed)
    await ask(proxy, read_request(1))
    assert len(device.requests) == 1
    assert proxy._stats["refused"] == 0


@pytest.mark.asyncio
async def test_client_which_is_not_allowed_is_refused(device, bridge):
    proxy = await bridge(allowed_clients=["10.1.2.3", "192.168.0.0/16", "fd00::/8"])
    assert not proxy.allowed("127.0.0.1")
    assert not proxy.allowed("not an address")
    assert proxy.allowed("192.168.44.1")
    assert proxy.allowed("fd00::1")
    assert await send_raw(proxy, read_request(1)) == b""
    assert device.connections == 0
    assert device.requests == []
    assert proxy._stats["refused"] == 1
