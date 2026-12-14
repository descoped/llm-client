package io.descoped.llm.client.error;

import io.descoped.llm.client.ProviderKind;
import java.util.Objects;

/**
 * Closed 9-variant profile validation error sum type ({@code spec/v0.1.md} §2.3).
 */
public sealed interface ProfileError
        permits ProfileError.UnknownField,
                ProfileError.InvalidId,
                ProfileError.InvalidCredentialRef,
                ProfileError.MissingCredentialRef,
                ProfileError.MissingBaseUrl,
                ProfileError.InvalidBaseUrl,
                ProfileError.InsecureBaseUrl,
                ProfileError.InvalidAzureConfig,
                ProfileError.FieldNotHonoured {

    /**
     * Returns the normative snake_case error kind string.
     *
     * @return error kind
     */
    default String kind() {
        return switch (this) {
            case UnknownField _ -> "unknown_field";
            case InvalidId _ -> "invalid_id";
            case InvalidCredentialRef _ -> "invalid_credential_ref";
            case MissingCredentialRef _ -> "missing_credential_ref";
            case MissingBaseUrl _ -> "missing_base_url";
            case InvalidBaseUrl _ -> "invalid_base_url";
            case InsecureBaseUrl _ -> "insecure_base_url";
            case InvalidAzureConfig _ -> "invalid_azure_config";
            case FieldNotHonoured _ -> "field_not_honoured";
        };
    }

    /**
     * Returns a human-readable diagnostic message.
     *
     * @return diagnostic message
     */
    default String message() {
        return switch (this) {
            case UnknownField(var field) -> "unknown profile field '" + field + "'";
            case InvalidId(var detail) -> "invalid profile id: " + detail;
            case InvalidCredentialRef(var detail) -> "invalid credential_ref: " + detail;
            case MissingCredentialRef(var pid) ->
                    "profile '" + pid + "' requires credential_ref";
            case MissingBaseUrl(var pid) -> "profile '" + pid + "' requires base_url";
            case InvalidBaseUrl(var detail) -> "invalid base_url: " + detail;
            case InsecureBaseUrl(var url) -> "insecure non-loopback http base_url: " + url;
            case InvalidAzureConfig(var detail) -> "invalid Azure configuration: " + detail;
            case FieldNotHonoured(var field, var kind) ->
                    "field '" + field + "' is not honoured for provider kind " + kind.wireValue();
        };
    }

    /**
     * Wraps this error into a {@link ProfileException}.
     *
     * @return runtime exception carrying this error
     */
    default ProfileException toException() {
        return new ProfileException(this);
    }

    /**
     * Unknown key present in profile object/map.
     *
     * @param field unknown field name
     */
    record UnknownField(String field) implements ProfileError {
        /** Compact constructor checking non-null field. */
        public UnknownField {
            Objects.requireNonNull(field, "field");
        }
    }

    /**
     * Invalid or missing profile identifier or malformed field type.
     *
     * @param detail diagnostic detail
     */
    record InvalidId(String detail) implements ProfileError {
        /** Compact constructor checking non-null detail. */
        public InvalidId {
            Objects.requireNonNull(detail, "detail");
        }
    }

    /**
     * Invalid credential reference identifier.
     *
     * @param detail diagnostic detail
     */
    record InvalidCredentialRef(String detail) implements ProfileError {
        /** Compact constructor checking non-null detail. */
        public InvalidCredentialRef {
            Objects.requireNonNull(detail, "detail");
        }
    }

    /**
     * Missing required {@code credential_ref}.
     *
     * @param profileId profile identifier
     */
    record MissingCredentialRef(String profileId) implements ProfileError {
        /** Compact constructor checking non-null profileId. */
        public MissingCredentialRef {
            Objects.requireNonNull(profileId, "profileId");
        }
    }

    /**
     * Missing required {@code base_url} on {@code openai_compatible}.
     *
     * @param profileId profile identifier
     */
    record MissingBaseUrl(String profileId) implements ProfileError {
        /** Compact constructor checking non-null profileId. */
        public MissingBaseUrl {
            Objects.requireNonNull(profileId, "profileId");
        }
    }

    /**
     * Malformed URL, disallowed scheme, or userinfo/query/fragment present.
     *
     * @param detail diagnostic detail
     */
    record InvalidBaseUrl(String detail) implements ProfileError {
        /** Compact constructor checking non-null detail. */
        public InvalidBaseUrl {
            Objects.requireNonNull(detail, "detail");
        }
    }

    /**
     * Plain {@code http://} URL targeting a non-loopback host.
     *
     * @param url rejected URL
     */
    record InsecureBaseUrl(String url) implements ProfileError {
        /** Compact constructor checking non-null url. */
        public InsecureBaseUrl {
            Objects.requireNonNull(url, "url");
        }
    }

    /**
     * Only one of {@code api_version} / {@code deployment} set, or blank.
     *
     * @param detail diagnostic detail
     */
    record InvalidAzureConfig(String detail) implements ProfileError {
        /** Compact constructor checking non-null detail. */
        public InvalidAzureConfig {
            Objects.requireNonNull(detail, "detail");
        }
    }

    /**
     * Azure-only field supplied on a non-{@code openai_compatible} provider kind.
     *
     * @param field field name
     * @param providerKind provider kind
     */
    record FieldNotHonoured(String field, ProviderKind providerKind) implements ProfileError {
        /** Compact constructor checking non-null arguments. */
        public FieldNotHonoured {
            Objects.requireNonNull(field, "field");
            Objects.requireNonNull(providerKind, "providerKind");
        }
    }
}
