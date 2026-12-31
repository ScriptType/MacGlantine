// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <memory>

#include <openssl/evp.h>
#include <openssl/rsa.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include "common/logging.h"
#include "core/internal_network/closed_network_identity.h"

namespace Network::ClosedNetwork {
namespace {

template <auto Free>
struct Deleter {
    void operator()(auto* object) const {
        Free(object);
    }
};
using Key = std::unique_ptr<EVP_PKEY, Deleter<EVP_PKEY_free>>;
using Certificate = std::unique_ptr<X509, Deleter<X509_free>>;

// A wildcard stands for one label only.
constexpr const char* ServerNames =
    "DNS:*.fromsoftware-game.net,DNS:*.lp1.t.npln.srv.nintendo.net";

Key MakeKey() {
    const std::unique_ptr<EVP_PKEY_CTX, Deleter<EVP_PKEY_CTX_free>> context{
        EVP_PKEY_CTX_new_id(EVP_PKEY_RSA, nullptr)};
    EVP_PKEY* key = nullptr;
    if (!context || EVP_PKEY_keygen_init(context.get()) <= 0 ||
        EVP_PKEY_CTX_set_rsa_keygen_bits(context.get(), 2048) <= 0 ||
        EVP_PKEY_keygen(context.get(), &key) <= 0) {
        return nullptr;
    }
    return Key{key};
}

bool AddExtension(X509* certificate, X509* issuer, int id, const char* value) {
    X509V3_CTX context;
    X509V3_set_ctx_nodb(&context);
    X509V3_set_ctx(&context, issuer, certificate, nullptr, nullptr, 0);
    const std::unique_ptr<X509_EXTENSION, Deleter<X509_EXTENSION_free>> extension{
        X509V3_EXT_conf_nid(nullptr, &context, id, value)};
    return extension && X509_add_ext(certificate, extension.get(), -1) == 1;
}

/// A certificate for `key`, signed with `issuer_key`. Without an issuer it is an authority and signs itself.
Certificate MakeCertificate(EVP_PKEY* key, X509* issuer, EVP_PKEY* issuer_key, const char* name) {
    Certificate certificate{X509_new()};
    X509* const x = certificate.get();
    if (x == nullptr) {
        return nullptr;
    }
    X509* const signer = issuer != nullptr ? issuer : x;
    const std::unique_ptr<X509_NAME, Deleter<X509_NAME_free>> subject{X509_NAME_new()};
    // The dates hold for any clock the user gives the console.
    const bool made =
        X509_set_version(x, 2) == 1 &&
        ASN1_INTEGER_set(X509_get_serialNumber(x), issuer != nullptr ? 2 : 1) == 1 &&
        // Two digits for the year: until 2049 a certificate must have them, and strict readers refuse four.
        ASN1_TIME_set_string(X509_getm_notBefore(x), "000101000000Z") == 1 &&
        ASN1_TIME_set_string(X509_getm_notAfter(x), "491231235959Z") == 1 &&
        X509_set_pubkey(x, key) == 1 &&
        subject &&
        X509_NAME_add_entry_by_txt(subject.get(), "CN", MBSTRING_ASC,
                                   reinterpret_cast<const unsigned char*>(name), -1, -1, 0) == 1 &&
        X509_set_subject_name(x, subject.get()) == 1 &&
        X509_set_issuer_name(x, X509_get_subject_name(signer)) == 1 &&
        AddExtension(x, signer, NID_basic_constraints,
                     issuer != nullptr ? "critical,CA:FALSE" : "critical,CA:TRUE") &&
        AddExtension(x, signer, NID_key_usage,
                     issuer != nullptr ? "critical,digitalSignature,keyEncipherment"
                                       : "critical,keyCertSign") &&
        AddExtension(x, signer, NID_subject_key_identifier, "hash") &&
        AddExtension(x, signer, NID_authority_key_identifier, "keyid") &&
        (issuer == nullptr || (AddExtension(x, signer, NID_ext_key_usage, "serverAuth") &&
                               AddExtension(x, signer, NID_subject_alt_name, ServerNames))) &&
        X509_sign(x, issuer_key, EVP_sha256()) != 0;
    return made ? std::move(certificate) : nullptr;
}

template <typename T>
std::vector<u8> ToDer(const T* object, int (*encode)(const T*, unsigned char**)) {
    const int size = encode(object, nullptr);
    std::vector<u8> der(size > 0 ? static_cast<size_t>(size) : 0);
    if (unsigned char* out = der.data(); !der.empty()) {
        encode(object, &out);
    }
    return der;
}

std::optional<Identity> MakeIdentity() {
    const Key authority_key = MakeKey();
    const Key server_key = MakeKey();
    if (!authority_key || !server_key) {
        LOG_ERROR(Network, "closed network: no keys for its servers");
        return std::nullopt;
    }
    const Certificate authority = MakeCertificate(authority_key.get(), nullptr, authority_key.get(),
                                                  "MacGlantine closed network, this run only");
    const Certificate server =
        authority ? MakeCertificate(server_key.get(), authority.get(), authority_key.get(),
                                    "MacGlantine closed network server")
                  : nullptr;
    if (!server) {
        LOG_ERROR(Network, "closed network: no certificates for its servers");
        return std::nullopt;
    }
    return Identity{
        .authority = ToDer<X509>(authority.get(), i2d_X509),
        .certificate = ToDer<X509>(server.get(), i2d_X509),
        .key = ToDer<EVP_PKEY>(server_key.get(), i2d_PrivateKey),
    };
}

} // Anonymous namespace

const std::optional<Identity>& GetIdentity() {
    static const std::optional<Identity> identity = MakeIdentity();
    return identity;
}

} // namespace Network::ClosedNetwork
