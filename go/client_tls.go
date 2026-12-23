package llmclient

import (
	"bytes"
	"crypto"
	"crypto/tls"
	"crypto/x509"
	"encoding/pem"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
)

// ClientIdentity is the certificate chain and private key a provider presents to a server that asks for a client
// certificate (spec §6.6).
//
// It keeps the key as ProviderCredential keeps a secret: in a mutable []byte behind a pointer, zeroed on Close().
// String(), GoString(), Format(), and LogValue() always emit <redacted:client_identity>. MarshalJSON() and
// MarshalText() always return an error. A provider reads it once, when it is built, so the caller may close it
// right after.
type ClientIdentity struct {
	mu                  sync.RWMutex
	certificateChainPEM string
	// privateKeyPEM is nil once closed.
	privateKeyPEM *secretBytes
}

// NewClientIdentity constructs a ClientIdentity. certificateChainPEM starts with the client's own certificate;
// privateKeyPEM is its unencrypted key as PKCS#8, PKCS#1 or SEC1.
func NewClientIdentity(certificateChainPEM, privateKeyPEM string) (*ClientIdentity, error) {
	identity := &ClientIdentity{
		certificateChainPEM: certificateChainPEM,
		privateKeyPEM:       &secretBytes{b: []byte(privateKeyPEM)},
	}
	if _, err := identity.certificate(); err != nil {
		_ = identity.Close()
		return nil, err
	}
	return identity, nil
}

// RedactedString returns <redacted:client_identity>.
func (i *ClientIdentity) RedactedString() string { return "<redacted:client_identity>" }

// String implements fmt.Stringer without revealing the key.
func (i *ClientIdentity) String() string { return i.RedactedString() }

// GoString implements fmt.GoStringer (%#v) without revealing the key.
func (i *ClientIdentity) GoString() string { return i.RedactedString() }

// Format implements fmt.Formatter so every verb emits <redacted:client_identity>.
func (i *ClientIdentity) Format(f fmt.State, _ rune) {
	_, _ = f.Write([]byte(i.RedactedString()))
}

// LogValue implements slog.LogValuer without revealing the key.
func (i *ClientIdentity) LogValue() slog.Value { return slog.StringValue(i.RedactedString()) }

// MarshalJSON always fails closed so an identity can never be serialized to JSON.
func (i *ClientIdentity) MarshalJSON() ([]byte, error) {
	return nil, errors.New("ClientIdentity cannot be serialized to JSON")
}

// MarshalText always fails closed so an identity can never be serialized to text.
func (i *ClientIdentity) MarshalText() ([]byte, error) {
	return nil, errors.New("ClientIdentity cannot be serialized to text")
}

// Close zeroes the private key in place. A provider built with the identity keeps working.
func (i *ClientIdentity) Close() error {
	if i == nil {
		return nil
	}
	i.mu.Lock()
	defer i.mu.Unlock()
	if i.privateKeyPEM != nil {
		clear(i.privateKeyPEM.b)
		i.privateKeyPEM = nil
	}
	return nil
}

// certificate reads the identity into what crypto/tls presents: the whole chain, in the order given.
func (i *ClientIdentity) certificate() (*tls.Certificate, error) {
	i.mu.RLock()
	defer i.mu.RUnlock()
	if i.privateKeyPEM == nil {
		return nil, NewConfigurationError("ClientOptions.ClientIdentity has been closed")
	}
	chain, err := readCertificates("ClientIdentity certificateChainPEM", i.certificateChainPEM)
	if err != nil {
		return nil, err
	}
	key, err := readPrivateKey(i.privateKeyPEM.b)
	if err != nil {
		return nil, err
	}
	// The public key of every type crypto/tls takes has this method.
	public, ok := key.Public().(interface{ Equal(crypto.PublicKey) bool })
	if !ok || !public.Equal(chain[0].PublicKey) {
		return nil, NewConfigurationError("ClientIdentity privateKeyPEM does not belong to the first certificate of the chain")
	}
	certificate := &tls.Certificate{PrivateKey: key, Leaf: chain[0]}
	for _, c := range chain {
		certificate.Certificate = append(certificate.Certificate, c.Raw)
	}
	return certificate, nil
}

// readPrivateKey reads the one unencrypted private key of text. The errors of the parsers are left out: they may
// describe the key.
func readPrivateKey(text []byte) (crypto.Signer, error) {
	blocks, complete := pemBlocks(text)
	defer func() {
		for _, block := range blocks {
			clear(block.Bytes)
		}
	}()
	unusable := NewConfigurationError("ClientIdentity privateKeyPEM must be one readable, unencrypted private key")
	if !complete {
		return nil, unusable
	}
	var found *pem.Block
	for _, block := range blocks {
		// OpenSSL writes EC PARAMETERS before an EC key, which names its curve itself.
		if block.Type == "EC PARAMETERS" {
			continue
		}
		// OpenSSL's older encrypted form keeps the label and says so in the header Proc-Type.
		if _, encrypted := block.Headers["Proc-Type"]; encrypted || found != nil {
			return nil, unusable
		}
		found = block
	}
	if found == nil {
		return nil, unusable
	}
	var key any
	var err error
	switch found.Type {
	case "PRIVATE KEY":
		key, err = x509.ParsePKCS8PrivateKey(found.Bytes)
	case "RSA PRIVATE KEY":
		key, err = x509.ParsePKCS1PrivateKey(found.Bytes)
	case "EC PRIVATE KEY":
		key, err = x509.ParseECPrivateKey(found.Bytes)
	default:
		return nil, unusable
	}
	if err != nil {
		return nil, unusable
	}
	// A PKCS#8 key may be one that signs nothing, such as X25519, which TLS has no use for.
	signer, ok := key.(crypto.Signer)
	if !ok {
		return nil, NewConfigurationError("ClientIdentity privateKeyPEM is a key of a type TLS does not take")
	}
	return signer, nil
}

// readCertificates reads the certificates of text, at least one and every one of them readable. option names the
// text in an error.
func readCertificates(option, text string) ([]*x509.Certificate, error) {
	blocks, complete := pemBlocks([]byte(text))
	if !complete {
		return nil, NewConfigurationError(option + " holds a PEM block that cannot be read")
	}
	if len(blocks) == 0 {
		return nil, NewConfigurationError(option + " must be one or more PEM certificates")
	}
	certificates := make([]*x509.Certificate, 0, len(blocks))
	for _, block := range blocks {
		if block.Type != "CERTIFICATE" {
			return nil, NewConfigurationError(option + " must hold no PEM block but certificates")
		}
		certificate, err := x509.ParseCertificate(block.Bytes)
		if err != nil {
			return nil, NewConfigurationError(option + " holds a certificate that cannot be read")
		}
		certificates = append(certificates, certificate)
	}
	return certificates, nil
}

// pemBlocks returns the PEM blocks of text, and whether they are all: pem.Decode passes over a block it cannot
// read without a word, so the lines that begin one are counted. Text outside the blocks is ignored, and so is a byte
// order mark, which would hide the first block.
func pemBlocks(text []byte) (blocks []*pem.Block, complete bool) {
	text = bytes.TrimPrefix(text, []byte("\ufeff"))
	begun := 0
	for line := range bytes.Lines(text) {
		line = bytes.TrimSpace(line)
		if bytes.HasPrefix(line, []byte("-----BEGIN ")) && bytes.HasSuffix(line, []byte("-----")) {
			begun++
		}
	}
	for {
		block, rest := pem.Decode(text)
		if block == nil {
			return blocks, len(blocks) == begun
		}
		blocks, text = append(blocks, block), rest
	}
}

// tlsConfig is the TLS configuration that TrustAnchorsPEM and ClientIdentity ask for (spec §6.6), nil when neither
// is set. The certificate chain and the host name of the server are verified with it as without it.
func (o ClientOptions) tlsConfig(profile *ProviderProfile) (*tls.Config, error) {
	if o.TrustAnchorsPEM == nil && o.ClientIdentity == nil {
		return nil, nil
	}
	if base := profile.BaseURL(); base != nil {
		if scheme, _, _ := strings.Cut(*base, "://"); strings.EqualFold(scheme, "http") {
			return nil, NewConfigurationError(
				"ClientOptions.TrustAnchorsPEM and ClientIdentity have no effect on an http:// base URL")
		}
	}
	config := &tls.Config{MinVersion: tls.VersionTLS12}
	if o.TrustAnchorsPEM != nil {
		anchors, err := readCertificates("ClientOptions.TrustAnchorsPEM", *o.TrustAnchorsPEM)
		if err != nil {
			return nil, err
		}
		config.RootCAs = x509.NewCertPool()
		for _, anchor := range anchors {
			config.RootCAs.AddCert(anchor)
		}
	}
	if o.ClientIdentity != nil {
		certificate, err := o.ClientIdentity.certificate()
		if err != nil {
			return nil, err
		}
		// From Certificates, crypto/tls would send none to a server that names other authorities.
		config.GetClientCertificate = func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
			return certificate, nil
		}
	}
	return config, nil
}
