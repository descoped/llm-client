package io.descoped.llm.client.internal.tls;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import java.io.ByteArrayInputStream;
import java.security.cert.CertificateException;
import java.security.cert.CertificateFactory;
import java.security.cert.X509Certificate;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.jspecify.annotations.Nullable;

/**
 * Reads PEM text (RFC 7468) as {@code spec/v0.3.md} §6.6 takes it: text outside the blocks is
 * ignored, and a block that is cut off, indented or not base64 is refused. An error names the
 * option and never holds any of its text.
 */
public final class Pem {
    private static final String CERTIFICATE = "CERTIFICATE";
    private static final Pattern BEGINS = Pattern.compile("[ \\t]*-----BEGIN ");
    private static final Pattern BEGIN = Pattern.compile("-----BEGIN ([^-]+)-----[ \\t]*");
    private static final Pattern END = Pattern.compile("-----END ([^-]+)-----[ \\t]*");

    private Pem() {}

    /** One block: its label and the bytes it holds, which the reader wipes. */
    record Block(String label, byte[] der) {
        void wipe() {
            Arrays.fill(der, (byte) 0);
        }
    }

    /**
     * The certificates of {@code pem}, at least one, every one of them readable and nothing else
     * beside them.
     *
     * @param option the name of the option the text comes from
     * @param pem the PEM text
     * @return the certificates, in the order given
     */
    public static List<X509Certificate> certificates(String option, String pem) {
        List<Block> blocks = blocks(option, pem);
        try {
            if (blocks.isEmpty() || blocks.stream().anyMatch(b -> !CERTIFICATE.equals(b.label()))) {
                throw refused(option, "must be one or more PEM certificates");
            }
            CertificateFactory factory = CertificateFactory.getInstance("X.509");
            List<X509Certificate> certificates = new ArrayList<>();
            for (Block block : blocks) {
                if (!(factory.generateCertificate(new ByteArrayInputStream(block.der()))
                                instanceof X509Certificate certificate)
                        // The factory passes over bytes after the certificate, and reads other forms.
                        || !Arrays.equals(certificate.getEncoded(), block.der())) {
                    throw unreadableCertificate(option);
                }
                certificates.add(certificate);
            }
            return List.copyOf(certificates);
        } catch (CertificateException _) {
            throw unreadableCertificate(option);
        } finally {
            blocks.forEach(Block::wipe);
        }
    }

    /** The blocks of {@code pem}, in order, for the caller to wipe. */
    static List<Block> blocks(String option, CharSequence pem) {
        List<Block> blocks = new ArrayList<>();
        byte[] base64 = new byte[pem.length()];
        int filled = 0;
        String label = null;
        try {
            // A byte order mark would hide the first block.
            int at = !pem.isEmpty() && pem.charAt(0) == '\uFEFF' ? 1 : 0;
            while (at < pem.length()) {
                int end = lineEnd(pem, at);
                CharSequence line = pem.subSequence(at, end);
                at = end + 1;
                if (label == null) {
                    label = opened(option, line);
                } else if (label.equals(label(END, line))) {
                    blocks.add(new Block(label, decode(option, base64, filled)));
                    label = null;
                    filled = 0;
                } else {
                    filled = append(option, line, base64, filled);
                }
            }
            if (label != null) {
                throw unreadable(option);
            }
            return blocks;
        } catch (RuntimeException ex) {
            blocks.forEach(Block::wipe);
            throw ex;
        } finally {
            Arrays.fill(base64, (byte) 0);
        }
    }

    /** The refusal of an option, by name and without its text. */
    static LlmProviderException refused(String option, String rule) {
        return new LlmProviderError.Configuration(option + " " + rule).toException();
    }

    private static LlmProviderException unreadable(String option) {
        return refused(option, "holds a PEM block that cannot be read");
    }

    private static LlmProviderException unreadableCertificate(String option) {
        return refused(option, "holds a certificate that cannot be read");
    }

    private static int lineEnd(CharSequence text, int from) {
        int end = from;
        while (end < text.length() && text.charAt(end) != '\n' && text.charAt(end) != '\r') {
            end++;
        }
        return end;
    }

    /** The label of the block that {@code line} opens, or {@code null} for text outside a block. */
    private static @Nullable String opened(String option, CharSequence line) {
        if (!BEGINS.matcher(line).lookingAt()) {
            return null;
        }
        String label = label(BEGIN, line);
        if (label == null) {
            throw unreadable(option);
        }
        return label;
    }

    /** The label of a block's first or last line, or {@code null} when {@code line} is not one. */
    private static @Nullable String label(Pattern boundary, CharSequence line) {
        Matcher matcher = boundary.matcher(line);
        return matcher.matches() ? matcher.group(1) : null;
    }

    private static int append(String option, CharSequence line, byte[] base64, int filled) {
        int next = filled;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (c >= 0x80) {
                throw unreadable(option);
            }
            if (c != ' ' && c != '\t') {
                base64[next++] = (byte) c;
            }
        }
        return next;
    }

    private static byte[] decode(String option, byte[] base64, int length) {
        byte[] exact = Arrays.copyOf(base64, length);
        byte[] decoded = new byte[length];
        try {
            // The decoder takes a last group without its padding, which RFC 7468 does not allow.
            if (length % 4 != 0) {
                throw unreadable(option);
            }
            return Arrays.copyOf(decoded, Base64.getDecoder().decode(exact, decoded));
        } catch (IllegalArgumentException _) {
            throw unreadable(option);
        } finally {
            Arrays.fill(exact, (byte) 0);
            Arrays.fill(decoded, (byte) 0);
        }
    }
}
