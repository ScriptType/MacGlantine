#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Ed25519 (RFC 8032) for appcast.sh's checks, without the Keychain or extra packages.

  sparkle_ed25519.py public KEYFILE        the base64 public key of a Sparkle private key file
                                           (generate_keys -x: the 32-byte seed, or the older
                                           96-byte form that ends with the public key)
  sparkle_ed25519.py verify PUBLIC FILE SIGNATURE
                                           exit 0 if SIGNATURE (base64, an enclosure's
                                           sparkle:edSignature) signs FILE for PUBLIC (base64)
"""
import base64
import hashlib
import sys

P = 2**255 - 19
L = 2**252 + 27742317777372353535851937790883648493
D = -121665 * pow(121666, P - 2, P) % P
SQRT_M1 = pow(2, (P - 1) // 4, P)


def add(a, b):
    A = (a[1] - a[0]) * (b[1] - b[0]) % P
    B = (a[1] + a[0]) * (b[1] + b[0]) % P
    C = 2 * a[3] * b[3] * D % P
    E = 2 * a[2] * b[2] % P
    e, f, g, h = B - A, E - C, E + C, B + A
    return (e * f % P, g * h % P, f * g % P, e * h % P)


def mul(s, point):
    result = (0, 1, 1, 0)
    while s > 0:
        if s & 1:
            result = add(result, point)
        point = add(point, point)
        s >>= 1
    return result


def recover_x(y, sign):
    if y >= P:
        return None
    x2 = (y * y - 1) * pow(D * y * y + 1, P - 2, P) % P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P:
        x = x * SQRT_M1 % P
    if (x * x - x2) % P:
        return None
    return P - x if (x & 1) != sign else x


GY = 4 * pow(5, P - 2, P) % P
GX = recover_x(GY, 0)
G = (GX, GY, 1, GX * GY % P)


def compress(point):
    zinv = pow(point[2], P - 2, P)
    x, y = point[0] * zinv % P, point[1] * zinv % P
    return int.to_bytes(y | ((x & 1) << 255), 32, 'little')


def decompress(data):
    y = int.from_bytes(data, 'little')
    sign, y = y >> 255, y & ((1 << 255) - 1)
    x = recover_x(y, sign)
    return None if x is None else (x, y, 1, x * y % P)


def same(a, b):
    return (a[0] * b[2] - b[0] * a[2]) % P == 0 and (a[1] * b[2] - b[1] * a[2]) % P == 0


def public_from_keyfile(path):
    raw = base64.b64decode(open(path).read().strip(), validate=True)
    if len(raw) == 96:
        return raw[64:]
    if len(raw) != 32:
        raise SystemExit(f'{path}: not a Sparkle EdDSA key ({len(raw)} bytes)')
    h = hashlib.sha512(raw).digest()
    a = int.from_bytes(h[:32], 'little') & ((1 << 254) - 8) | (1 << 254)
    return compress(mul(a, G))


def verify(public, path, signature):
    A, R = decompress(public), decompress(signature[:32])
    s = int.from_bytes(signature[32:], 'little')
    if len(public) != 32 or len(signature) != 64 or A is None or R is None or s >= L:
        return False
    digest = hashlib.sha512(signature[:32] + public)
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    h = int.from_bytes(digest.digest(), 'little') % L
    return same(mul(s, G), add(R, mul(h, A)))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'public':
        print(base64.b64encode(public_from_keyfile(sys.argv[2])).decode())
    elif len(sys.argv) == 5 and sys.argv[1] == 'verify':
        ok = verify(base64.b64decode(sys.argv[2]), sys.argv[3], base64.b64decode(sys.argv[4]))
        sys.exit(0 if ok else 1)
    else:
        sys.exit(__doc__)
