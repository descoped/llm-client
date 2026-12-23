#!/bin/sh
# Makes the certificates and keys of the TLS scenarios (spec section 6.6). They are test data: nothing trusts them.
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
days=36500

authority() { # name
  openssl ecparam -name prime256v1 -genkey -noout -out "$work/$1.key"
  printf '%s\n' '[req]' 'distinguished_name=dn' 'x509_extensions=v3' '[dn]' '[v3]' \
    'basicConstraints=critical,CA:TRUE' 'keyUsage=critical,keyCertSign,cRLSign' \
    'subjectKeyIdentifier=hash' > "$work/ca.cnf"
  openssl req -x509 -new -key "$work/$1.key" -days $days -subj "/CN=llm-client TCK $1" \
    -config "$work/ca.cnf" -out "$1.pem"
}

certificate() { # name, usage, subject alternative name, key file
  openssl req -new -key "$4" -subj "/CN=llm-client TCK $1" -out "$work/$1.csr"
  printf '%s\n' 'basicConstraints=critical,CA:FALSE' 'keyUsage=critical,digitalSignature' \
    "extendedKeyUsage=$2" "subjectAltName=$3" 'subjectKeyIdentifier=hash' \
    'authorityKeyIdentifier=keyid' > "$work/$1.ext"
  openssl x509 -req -in "$work/$1.csr" -CA authority.pem -CAkey "$work/authority.key" \
    -set_serial "0x$(openssl rand -hex 8)" -days $days -extfile "$work/$1.ext" -out "$1.pem"
}

authority authority
authority other-authority

for name in server other-host client-ec; do
  openssl ecparam -name prime256v1 -genkey -noout -out "$work/$name.sec1"
  openssl pkcs8 -topk8 -nocrypt -in "$work/$name.sec1" -out "$work/$name.pkcs8"
done
openssl genrsa -traditional -out "$work/client-rsa.pkcs1" 2048

certificate server serverAuth 'IP:127.0.0.1,DNS:localhost' "$work/server.sec1"
certificate other-host serverAuth 'DNS:other.example' "$work/other-host.sec1"
certificate client-ec clientAuth 'DNS:client.example' "$work/client-ec.sec1"
certificate client-rsa clientAuth 'DNS:client.example' "$work/client-rsa.pkcs1"

cp "$work/server.pkcs8" server.key
cp "$work/other-host.pkcs8" other-host.key
cp "$work/client-ec.pkcs8" client-ec.pkcs8.key
cp "$work/client-ec.sec1" client-ec.sec1.key
cp "$work/client-rsa.pkcs1" client-rsa.pkcs1.key
openssl pkcs8 -topk8 -v2 aes-256-cbc -passout pass:test -in "$work/client-ec.sec1" -out client-ec.encrypted.key
