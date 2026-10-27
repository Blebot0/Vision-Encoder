"""Minimal PNG read and write for 8-bit masks and QuickDraw bitmaps."""

import struct
import zlib


def write_gray_png(path, width, height, pixels):
    if len(pixels) != width * height:
        raise ValueError("pixel count does not match width*height")
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        raw.extend(pixels[y * width:(y + 1) * width])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw))) + _chunk(b"IEND", b"")
    with open(path, "wb") as handle:
        handle.write(png)


def read_indices(path):
    """Return (width, height, bytes) where each byte is the mask index or gray value."""
    with open(path, "rb") as handle:
        blob = handle.read()
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a png: %s" % path)
    offset = 8
    width = height = None
    bit_depth = color_type = interlace = None
    idat = bytearray()
    while offset < len(blob):
        length = struct.unpack(">I", blob[offset:offset + 4])[0]
        tag = blob[offset + 4:offset + 8]
        data = blob[offset + 8:offset + 8 + length]
        offset += 12 + length
        if tag == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", data)
        elif tag == b"IDAT":
            idat.extend(data)
        elif tag == b"IEND":
            break
    if width is None:
        raise ValueError("png missing IHDR: %s" % path)
    if bit_depth != 8 or interlace != 0:
        raise ValueError("unsupported png layout in %s" % path)
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type)
    if channels is None:
        raise ValueError("unsupported png color type in %s" % path)
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    values = bytearray(width * height)
    prev = bytearray(stride)
    cursor = 0
    for y in range(height):
        filt = raw[cursor]
        row = bytearray(raw[cursor + 1:cursor + 1 + stride])
        cursor += 1 + stride
        for x in range(stride):
            left = row[x - channels] if x >= channels else 0
            up = prev[x]
            up_left = prev[x - channels] if x >= channels else 0
            if filt == 0:
                val = row[x]
            elif filt == 1:
                val = (row[x] + left) & 255
            elif filt == 2:
                val = (row[x] + up) & 255
            elif filt == 3:
                val = (row[x] + ((left + up) // 2)) & 255
            elif filt == 4:
                val = (row[x] + _paeth(left, up, up_left)) & 255
            else:
                raise ValueError("bad png filter in %s" % path)
            row[x] = val
        prev = row
        for x in range(width):
            values[y * width + x] = row[x * channels]
    return width, height, values


def histogram(path):
    _width, _height, values = read_indices(path)
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _paeth(left, up, up_left):
    estimate = left + up - up_left
    da = abs(estimate - left)
    db = abs(estimate - up)
    dc = abs(estimate - up_left)
    if da <= db and da <= dc:
        return left
    if db <= dc:
        return up
    return up_left


def _chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
