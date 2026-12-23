package io.descoped.llm.client.internal.tls;

import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.KeyFactory;
import java.security.NoSuchAlgorithmException;
import java.security.PrivateKey;
import java.security.PublicKey;
import java.security.Signature;
import java.security.cert.X509Certificate;
import java.security.interfaces.RSAKey;
import java.security.spec.MGF1ParameterSpec;
import java.security.spec.PKCS8EncodedKeySpec;
import java.security.spec.PSSParameterSpec;
import java.util.Arrays;
import java.util.List;

/**
 * The private key of a client certificate ({@code spec/v0.3.md} §6.6), read from PKCS#8, PKCS#1 or
 * SEC1 and kept as PKCS#8, and the proof that it belongs to the certificate.
 */
public final class ClientKey {
    private static final String IDENTITY = "ClientIdentity";
    private static final String OPTION = IDENTITY + ".privateKeyPem";
    private static final String KEY_RULE = "must be one unencrypted private key";
    /** OpenSSL writes it before an EC key. */
    private static final String EC_PARAMETERS = "EC PARAMETERS";

    private static final byte[] VERSION_0 = {0x02, 0x01, 0x00};
    private static final byte[] PROOF = "llm-client".getBytes(StandardCharsets.US_ASCII);

    private ClientKey() {}

    /**
     * Reads the one private key of {@code pem} and checks that it belongs to {@code own}.
     *
     * @param own the client's own certificate
     * @param pem the PEM text of the key
     * @return the key as PKCS#8, for the caller to wipe
     */
    public static byte[] pkcs8(X509Certificate own, CharSequence pem) {
        List<Pem.Block> blocks = Pem.blocks(OPTION, pem);
        byte[] pkcs8;
        try {
            List<Pem.Block> keys =
                    blocks.stream().filter(b -> !EC_PARAMETERS.equals(b.label())).toList();
            if (keys.size() != 1) {
                throw Pem.refused(OPTION, KEY_RULE);
            }
            byte[] der = keys.getFirst().der();
            pkcs8 =
                    switch (keys.getFirst().label()) {
                        case "PRIVATE KEY" -> der.clone();
                        case "RSA PRIVATE KEY", "EC PRIVATE KEY" ->
                                wrapped(own.getPublicKey(), der);
                        default -> throw Pem.refused(OPTION, KEY_RULE);
                    };
        } finally {
            blocks.forEach(Pem.Block::wipe);
        }
        try {
            checkBelongs(own.getPublicKey(), privateKey(own, pkcs8));
            return pkcs8;
        } catch (RuntimeException ex) {
            Arrays.fill(pkcs8, (byte) 0);
            throw ex;
        }
    }

    /**
     * The key as the TLS stack takes it.
     *
     * @param own the client's own certificate
     * @param pkcs8 its key as PKCS#8
     * @return the private key
     */
    public static PrivateKey privateKey(X509Certificate own, byte[] pkcs8) {
        try {
            return KeyFactory.getInstance(own.getPublicKey().getAlgorithm())
                    .generatePrivate(new PKCS8EncodedKeySpec(pkcs8));
        } catch (GeneralSecurityException | RuntimeException _) {
            throw Pem.refused(OPTION, "cannot be read as a key of its certificate's type");
        }
    }

    /**
     * A PKCS#1 or SEC1 key as PKCS#8 (RFC 5958 §2): the same bytes behind the algorithm of the key,
     * which is its certificate's, a curve included.
     */
    private static byte[] wrapped(PublicKey own, byte[] der) {
        byte[] octets = tlv(0x04, der);
        try {
            return tlv(0x30, VERSION_0, algorithm(own), octets);
        } finally {
            Arrays.fill(octets, (byte) 0);
        }
    }

    /** The {@code AlgorithmIdentifier}, the first field of a {@code SubjectPublicKeyInfo}. */
    private static byte[] algorithm(PublicKey key) {
        ByteBuffer info = ByteBuffer.wrap(key.getEncoded());
        readLength(info);
        int start = info.position();
        int length = readLength(info);
        return Arrays.copyOfRange(info.array(), start, info.position() + length);
    }

    /** Reads the tag and the length of a DER value, and returns the length. */
    private static int readLength(ByteBuffer der) {
        der.get();
        int first = der.get() & 0xff;
        if (first < 0x80) {
            return first;
        }
        int length = 0;
        for (int i = 0; i < (first & 0x7f); i++) {
            length = length << 8 | der.get() & 0xff;
        }
        return length;
    }

    /** One DER value: a tag, the length, and the parts one after the other. */
    private static byte[] tlv(int tag, byte[]... parts) {
        int length = 0;
        for (byte[] part : parts) {
            length += part.length;
        }
        // From 128 on, a count of bytes comes first and the length follows in them.
        int lengthBytes = length < 0x80 ? 0 : (39 - Integer.numberOfLeadingZeros(length)) / 8;
        ByteBuffer der = ByteBuffer.allocate(2 + lengthBytes + length);
        der.put((byte) tag);
        der.put((byte) (lengthBytes == 0 ? length : 0x80 | lengthBytes));
        for (int i = lengthBytes - 1; i >= 0; i--) {
            der.put((byte) (length >>> 8 * i));
        }
        for (byte[] part : parts) {
            der.put(part);
        }
        return der.array();
    }

    /** Signs a few bytes with the key and verifies them with the certificate's. */
    private static void checkBelongs(PublicKey own, PrivateKey key) {
        byte[] signed;
        try {
            Signature signature = signature(own);
            signature.initSign(key);
            signature.update(PROOF);
            signed = signature.sign();
        } catch (GeneralSecurityException | RuntimeException _) {
            // A curve the JDK reads but has no signature for fails here too.
            throw Pem.refused(IDENTITY, "has a key that TLS does not take");
        }
        boolean belongs;
        try {
            Signature signature = signature(own);
            signature.initVerify(own);
            signature.update(PROOF);
            belongs = signature.verify(signed);
        } catch (GeneralSecurityException | RuntimeException _) {
            belongs = false;
        }
        if (!belongs) {
            throw Pem.refused(IDENTITY, "has a key that does not belong to its certificate");
        }
    }

    /** The signature for the key types that JSSE authenticates a client with. */
    private static Signature signature(PublicKey own) throws GeneralSecurityException {
        return switch (own.getAlgorithm()) {
            case "RSA" -> Signature.getInstance("SHA256withRSA");
            case "EC" -> Signature.getInstance("SHA256withECDSA");
            case "EdDSA" -> Signature.getInstance("EdDSA");
            case "RSASSA-PSS" -> {
                Signature pss = Signature.getInstance("RSASSA-PSS");
                pss.setParameter(
                        own instanceof RSAKey rsa && rsa.getParams() instanceof PSSParameterSpec required
                                ? required
                                : new PSSParameterSpec("SHA-256", "MGF1", MGF1ParameterSpec.SHA256, 32, 1));
                yield pss;
            }
            default -> throw new NoSuchAlgorithmException(own.getAlgorithm());
        };
    }
}
