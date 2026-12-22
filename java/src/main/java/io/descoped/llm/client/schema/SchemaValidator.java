package io.descoped.llm.client.schema;

import static io.descoped.llm.client.internal.CodePointOrder.CODE_POINT_ORDER;

import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.TreeMap;

/**
 * Cross-provider JSON Schema dialect validator ({@code spec/v0.1.md} §5.2) and OpenAI strict tool
 * schema predicate ({@code spec/v0.1.md} §5.3).
 */
public final class SchemaValidator {
    /** Maximum total optional object properties permitted across a strict schema. */
    public static final int MAX_OPTIONAL_PARAMETERS = 24;
    /** Maximum total {@code anyOf} branches permitted across a strict schema. */
    public static final int MAX_ANY_OF_PARAMETERS = 16;

    private static final Set<String> ALLOWED_FORMATS =
            Set.of(
                    "date-time",
                    "time",
                    "date",
                    "duration",
                    "email",
                    "hostname",
                    "uri",
                    "ipv4",
                    "ipv6",
                    "uuid");

    private static final Set<String> OPENAI_STRICT_FORMATS =
            Set.of(
                    "date-time",
                    "time",
                    "date",
                    "duration",
                    "email",
                    "hostname",
                    "ipv4",
                    "ipv6",
                    "uuid");

    private static final List<String> DISALLOWED_DIALECT_KEYWORDS =
            List.of(
                    "oneOf",
                    "minimum",
                    "maximum",
                    "exclusiveMinimum",
                    "exclusiveMaximum",
                    "multipleOf",
                    "minLength",
                    "maxLength",
                    "pattern",
                    "maxItems",
                    "uniqueItems");

    private static final Set<String> ALLOWED_TYPES =
            Set.of("object", "array", "string", "integer", "number", "boolean", "null");

    private static final Set<String> OPENAI_ANY_KEYS =
            Set.of("type", "description", "enum", "const", "anyOf", "$ref", "$defs");

    private SchemaValidator() {}

    /**
     * Validates a structured-output JSON Schema against the cross-provider strict dialect without
     * mutating or polyfilling it.
     *
     * @param schema JSON Schema value
     * @return empty if valid, otherwise the first depth-first {@link DialectViolation}
     */
    public static Optional<DialectViolation> validateDialect(JsonValue schema) {
        Objects.requireNonNull(schema, "schema");
        Optional<JsonValue.JsonObject> rootOpt = schema.asObject();
        if (rootOpt.isEmpty()) {
            return Optional.of(new DialectViolation("", "schema must be a JSON object"));
        }
        JsonValue.JsonObject root = rootOpt.get();

        TreeMap<String, JsonValue> defs = new TreeMap<>(CODE_POINT_ORDER);
        for (String container : List.of("$defs", "definitions")) {
            Optional<JsonValue.JsonObject> mapOpt = root.getObject(container);
            if (mapOpt.isPresent()) {
                for (Map.Entry<String, JsonValue> entry : mapOpt.get().fields().entrySet()) {
                    defs.put(
                            "#/" + container + "/" + escapeJsonPointer(entry.getKey()),
                            entry.getValue());
                }
            }
        }

        Optional<DialectViolation> cycle = checkRefCycles(defs);
        if (cycle.isPresent()) {
            return cycle;
        }

        Counts counts = new Counts();
        Optional<DialectViolation> violation = walkDialect(schema, "", defs, counts);
        if (violation.isPresent()) {
            return violation;
        }
        if (counts.optionalCount > MAX_OPTIONAL_PARAMETERS) {
            return Optional.of(
                    new DialectViolation(
                            "",
                            "optional parameter count "
                                    + counts.optionalCount
                                    + " exceeds limit "
                                    + MAX_OPTIONAL_PARAMETERS));
        }
        if (counts.anyOfCount > MAX_ANY_OF_PARAMETERS) {
            return Optional.of(
                    new DialectViolation(
                            "",
                            "anyOf branch count "
                                    + counts.anyOfCount
                                    + " exceeds limit "
                                    + MAX_ANY_OF_PARAMETERS));
        }
        return Optional.empty();
    }

    /**
     * Evaluates whether a function tool schema conforms to OpenAI's {@code strict: true} subset
     * ({@code spec/v0.1.md} §5.3).
     *
     * @param schema JSON Schema value
     * @return {@code true} if OpenAI strict-conformant
     */
    public static boolean isStrictConformant(JsonValue schema) {
        Objects.requireNonNull(schema, "schema");
        Optional<JsonValue.JsonObject> rootOpt = schema.asObject();
        if (rootOpt.isEmpty()) {
            return false;
        }
        JsonValue.JsonObject root = rootOpt.get();
        if (!"object".equals(root.getString("type").orElse(null)) || root.containsKey("anyOf")) {
            return false;
        }
        return checkOpenAiStrictNode(schema);
    }

    private static boolean checkOpenAiStrictNode(JsonValue node) {
        Optional<JsonValue.JsonObject> objOpt = node.asObject();
        if (objOpt.isEmpty()) {
            return false;
        }
        JsonValue.JsonObject obj = objOpt.get();
        String ty = obj.getString("type").orElse(null);

        for (String key : obj.fields().keySet()) {
            boolean allowed = OPENAI_ANY_KEYS.contains(key);
            if (!allowed && ty != null) {
                allowed =
                        switch (ty) {
                            case "object" ->
                                    key.equals("properties")
                                            || key.equals("required")
                                            || key.equals("additionalProperties");
                            case "array" ->
                                    key.equals("items")
                                            || key.equals("minItems")
                                            || key.equals("maxItems");
                            case "string" -> key.equals("pattern") || key.equals("format");
                            case "number", "integer" ->
                                    key.equals("multipleOf")
                                            || key.equals("maximum")
                                            || key.equals("exclusiveMaximum")
                                            || key.equals("minimum")
                                            || key.equals("exclusiveMinimum");
                            default -> false;
                        };
            }
            if (!allowed) {
                return false;
            }
        }

        if (obj.containsKey("format")) {
            String fmt = obj.getString("format").orElse(null);
            if (fmt == null || !OPENAI_STRICT_FORMATS.contains(fmt)) {
                return false;
            }
        }

        if ("object".equals(ty)) {
            if (!Boolean.FALSE.equals(obj.getBoolean("additionalProperties").orElse(null))) {
                return false;
            }
            Optional<JsonValue.JsonObject> propsOpt = obj.getObject("properties");
            if (propsOpt.isPresent() && !propsOpt.get().isEmpty()) {
                Optional<JsonValue.JsonArray> reqArrOpt = obj.getArray("required");
                if (reqArrOpt.isEmpty()) {
                    return false;
                }
                Set<String> req = new HashSet<>();
                for (JsonValue item : reqArrOpt.get().elements()) {
                    item.asString().ifPresent(req::add);
                }
                for (Map.Entry<String, JsonValue> entry : propsOpt.get().fields().entrySet()) {
                    if (!req.contains(entry.getKey()) || !checkOpenAiStrictNode(entry.getValue())) {
                        return false;
                    }
                }
            }
        }

        JsonValue items = obj.get("items");
        if (items != null && (items.asObject().isEmpty() || !checkOpenAiStrictNode(items))) {
            return false;
        }

        JsonValue anyOf = obj.get("anyOf");
        if (anyOf != null) {
            Optional<JsonValue.JsonArray> arrOpt = anyOf.asArray();
            if (arrOpt.isEmpty()) {
                return false;
            }
            for (JsonValue branch : arrOpt.get().elements()) {
                if (!checkOpenAiStrictNode(branch)) {
                    return false;
                }
            }
        }

        JsonValue defs = obj.get("$defs");
        if (defs != null) {
            Optional<JsonValue.JsonObject> mapOpt = defs.asObject();
            if (mapOpt.isEmpty()) {
                return false;
            }
            for (JsonValue defVal : mapOpt.get().fields().values()) {
                if (!checkOpenAiStrictNode(defVal)) {
                    return false;
                }
            }
        }

        return true;
    }

    private static Optional<DialectViolation> walkDialect(
            JsonValue node, String path, TreeMap<String, JsonValue> defs, Counts counts) {
        Optional<JsonValue.JsonObject> objOpt = node.asObject();
        if (objOpt.isEmpty()) {
            return Optional.of(new DialectViolation(path, "schema node must be an object"));
        }
        JsonValue.JsonObject obj = objOpt.get();

        for (String kw : DISALLOWED_DIALECT_KEYWORDS) {
            if (obj.containsKey(kw)) {
                return Optional.of(
                        new DialectViolation(
                                path,
                                "keyword '" + kw + "' is not allowed in cross-provider dialect"));
            }
        }

        if (obj.containsKey("$ref")) {
            Optional<String> refOpt = obj.getString("$ref");
            if (refOpt.isEmpty()) {
                return Optional.of(new DialectViolation(path, "$ref must be a string"));
            }
            String ref = refOpt.get();
            if (!ref.startsWith("#/")) {
                return Optional.of(
                        new DialectViolation(path, "external $ref '" + ref + "' is not allowed"));
            }
            if (!defs.containsKey(ref)) {
                return Optional.of(
                        new DialectViolation(path, "unresolved internal $ref '" + ref + "'"));
            }
        }

        if (obj.containsKey("format")) {
            Optional<String> fmtOpt = obj.getString("format");
            if (fmtOpt.isEmpty()) {
                return Optional.of(new DialectViolation(path, "format must be a string"));
            }
            String fmt = fmtOpt.get();
            if (!ALLOWED_FORMATS.contains(fmt)) {
                return Optional.of(
                        new DialectViolation(path, "unsupported string format '" + fmt + "'"));
            }
        }

        if (obj.containsKey("minItems")) {
            Optional<Long> minItemsOpt = obj.getLong("minItems");
            if (minItemsOpt.isEmpty() || (minItemsOpt.get() != 0L && minItemsOpt.get() != 1L)) {
                return Optional.of(
                        new DialectViolation(
                                path, "minItems must be 0 or 1 in cross-provider dialect"));
            }
        }

        if (obj.containsKey("type")) {
            Optional<String> tyOpt = obj.getString("type");
            if (tyOpt.isEmpty()) {
                return Optional.of(new DialectViolation(path, "type must be a string"));
            }
            String ty = tyOpt.get();
            if (!ALLOWED_TYPES.contains(ty)) {
                return Optional.of(
                        new DialectViolation(path, "unsupported JSON Schema type '" + ty + "'"));
            }
            if ("object".equals(ty)
                    && !Boolean.FALSE.equals(obj.getBoolean("additionalProperties").orElse(null))) {
                return Optional.of(
                        new DialectViolation(
                                path, "object schema must specify additionalProperties: false"));
            }
        }

        // `properties` holds schema nodes whatever the node's `type` (or its absence).
        Optional<JsonValue.JsonObject> propsOpt = obj.getObject("properties");
        if (propsOpt.isPresent()) {
            Set<String> required = new HashSet<>();
            obj.getArray("required")
                    .ifPresent(
                            arr -> {
                                for (JsonValue v : arr.elements()) {
                                    v.asString().ifPresent(required::add);
                                }
                            });
            String propsBase = childPointer(path, "properties");
            for (Map.Entry<String, JsonValue> entry : byCodePoint(propsOpt.get()).entrySet()) {
                if (!required.contains(entry.getKey())) {
                    counts.optionalCount++;
                }
                Optional<DialectViolation> childErr =
                        walkDialect(
                                entry.getValue(),
                                childPointer(propsBase, entry.getKey()),
                                defs,
                                counts);
                if (childErr.isPresent()) {
                    return childErr;
                }
            }
        }

        JsonValue items = obj.get("items");
        if (items != null) {
            Optional<DialectViolation> itemsErr =
                    walkDialect(items, childPointer(path, "items"), defs, counts);
            if (itemsErr.isPresent()) {
                return itemsErr;
            }
        }

        Optional<JsonValue.JsonArray> anyOfOpt = obj.getArray("anyOf");
        if (anyOfOpt.isPresent()) {
            List<JsonValue> branches = anyOfOpt.get().elements();
            counts.anyOfCount += branches.size();
            String anyOfBase = childPointer(path, "anyOf");
            for (int i = 0; i < branches.size(); i++) {
                Optional<DialectViolation> branchErr =
                        walkDialect(
                                branches.get(i),
                                childPointer(anyOfBase, Integer.toString(i)),
                                defs,
                                counts);
                if (branchErr.isPresent()) {
                    return branchErr;
                }
            }
        }

        if (path.isEmpty()) {
            for (String container : List.of("$defs", "definitions")) {
                Optional<JsonValue.JsonObject> mapOpt = obj.getObject(container);
                if (mapOpt.isPresent()) {
                    String defBase = childPointer(path, container);
                    for (Map.Entry<String, JsonValue> entry : byCodePoint(mapOpt.get()).entrySet()) {
                        Optional<DialectViolation> defErr =
                                walkDialect(
                                        entry.getValue(),
                                        childPointer(defBase, entry.getKey()),
                                        defs,
                                        counts);
                        if (defErr.isPresent()) {
                            return defErr;
                        }
                    }
                }
            }
        }

        return Optional.empty();
    }

    /** The object's fields in code-point order of their names, the walk order of spec §5.2. */
    private static TreeMap<String, JsonValue> byCodePoint(JsonValue.JsonObject obj) {
        TreeMap<String, JsonValue> sorted = new TreeMap<>(CODE_POINT_ORDER);
        sorted.putAll(obj.fields());
        return sorted;
    }

    /** Finds a recursive {@code $ref}: an iterative depth-first search over the root's definitions. */
    private static Optional<DialectViolation> checkRefCycles(TreeMap<String, JsonValue> defs) {
        record Visit(String node, Iterator<String> refs) {}
        Set<String> open = new HashSet<>();
        Set<String> closed = new HashSet<>();
        for (String start : defs.keySet()) {
            if (closed.contains(start)) {
                continue;
            }
            Deque<Visit> path = new ArrayDeque<>();
            open.add(start);
            path.push(new Visit(start, refsOf(defs.get(start))));
            while (!path.isEmpty()) {
                Visit top = path.element();
                if (!top.refs.hasNext()) {
                    path.pop();
                    open.remove(top.node);
                    closed.add(top.node);
                    continue;
                }
                String target = top.refs.next();
                if (open.contains(target)) {
                    return Optional.of(
                            new DialectViolation(
                                    stripLeadingHash(top.node),
                                    "recursive $ref cycle detected at '" + target + "'"));
                }
                if (defs.containsKey(target) && !closed.contains(target)) {
                    open.add(target);
                    path.push(new Visit(target, refsOf(defs.get(target))));
                }
            }
        }
        return Optional.empty();
    }

    private static Iterator<String> refsOf(JsonValue definition) {
        List<String> refs = new ArrayList<>();
        collectRefs(definition, refs);
        return refs.iterator();
    }

    /**
     * Adds the {@code $ref}s of a schema node, its own first and then those below it in code-point
     * order of its keys. A property may have the name of a definition container, so names are not
     * keywords.
     */
    private static void collectRefs(JsonValue node, List<String> out) {
        switch (node) {
            case JsonValue.JsonObject obj -> {
                if (obj.fields().get("$ref") instanceof JsonValue.JsonString(var r)) {
                    out.add(r);
                }
                byCodePoint(obj)
                        .forEach(
                                (key, value) -> {
                                    if (key.equals("properties")
                                            && value instanceof JsonValue.JsonObject properties) {
                                        byCodePoint(properties)
                                                .values()
                                                .forEach(property -> collectRefs(property, out));
                                    } else if (!key.equals("$defs")
                                            && !key.equals("definitions")) {
                                        collectRefs(value, out);
                                    }
                                });
            }
            case JsonValue.JsonArray(var elements) -> {
                for (JsonValue item : elements) {
                    collectRefs(item, out);
                }
            }
            case JsonValue.JsonNull _,
                    JsonValue.JsonBool _,
                    JsonValue.JsonNumber _,
                    JsonValue.JsonString _ -> {}
        }
    }

    private static String escapeJsonPointer(String segment) {
        return segment.replace("~", "~0").replace("/", "~1");
    }

    private static String childPointer(String base, String segment) {
        return base + "/" + escapeJsonPointer(segment);
    }

    private static String stripLeadingHash(String ref) {
        return ref.startsWith("#") ? ref.substring(1) : ref;
    }

    private static final class Counts {
        int optionalCount;
        int anyOfCount;
    }
}
