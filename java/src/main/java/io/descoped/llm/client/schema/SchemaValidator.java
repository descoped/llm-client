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
import java.util.regex.Pattern;

/**
 * Cross-provider JSON Schema dialect validator ({@code spec/v0.3.md} §5.2) and OpenAI strict tool
 * schema predicate ({@code spec/v0.3.md} §5.3).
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

    private static final Set<String> OPENAI_NUMBER_KEYS =
            Set.of("multipleOf", "maximum", "exclusiveMaximum", "minimum", "exclusiveMinimum");

    /** The keywords OpenAI's strict subset allows besides those of any type, by type. */
    private static final Map<String, Set<String>> OPENAI_TYPE_KEYS =
            Map.of(
                    "object", Set.of("properties", "required", "additionalProperties"),
                    "array", Set.of("items", "minItems", "maxItems"),
                    "string", Set.of("minLength", "maxLength", "pattern", "format"),
                    "number", OPENAI_NUMBER_KEYS,
                    "integer", OPENAI_NUMBER_KEYS);

    /** The deepest OpenAI's strict mode takes objects nested in each other, as the schema is written. */
    private static final int MAX_STRICT_OBJECT_LEVELS = 10;

    private static final Pattern LOOKAROUND = Pattern.compile("\\(\\?<?[=!]");
    private static final String DEFS_PREFIX = "#/$defs/";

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
     * ({@code spec/v0.3.md} §5.3).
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
        return isStrictNode(root, root.getObject("$defs").orElse(JsonValue.emptyObject()), 0);
    }

    /** Whether a node and all below it are in OpenAI's strict subset; {@code level} counts the objects around it. */
    private static boolean isStrictNode(JsonValue node, JsonValue.JsonObject definitions, int level) {
        if (!(node instanceof JsonValue.JsonObject obj)) {
            return false;
        }
        JsonValue ref = obj.get("$ref");
        if (ref != null) {
            return obj.fields().size() == 1 && isStrictRef(ref, definitions);
        }
        Optional<List<String>> named = strictTypes(obj);
        if (named.isEmpty()) {
            return false;
        }
        List<String> types = named.get();
        if (types.isEmpty() && !obj.containsKey("enum") && !obj.containsKey("anyOf")) {
            return false;
        }
        if (types.contains("array") && !obj.containsKey("items")) {
            return false;
        }
        boolean isObject = types.contains("object");
        int own = isObject ? level + 1 : level;
        if (isObject && (own > MAX_STRICT_OBJECT_LEVELS || !isStrictObject(obj))) {
            return false;
        }
        return obj.fields().entrySet().stream()
                .allMatch(
                        field ->
                                isStrictKeyword(types, field.getKey())
                                        && isStrictValue(field.getKey(), field.getValue(), definitions, own));
    }

    /** The types a node names, none when it has no {@code type}; empty for a {@code type} OpenAI refuses. */
    private static Optional<List<String>> strictTypes(JsonValue.JsonObject node) {
        JsonValue type = node.get("type");
        if (type == null) {
            return Optional.of(List.of());
        }
        List<JsonValue> names = type instanceof JsonValue.JsonArray list ? list.elements() : List.of(type);
        List<String> types = names.stream().flatMap(name -> name.asString().stream()).distinct().toList();
        boolean known = types.size() == names.size() && ALLOWED_TYPES.containsAll(types);
        return known && !types.isEmpty() ? Optional.of(types) : Optional.empty();
    }

    /** Whether OpenAI allows a keyword in a strict node that has one of {@code types}. */
    private static boolean isStrictKeyword(List<String> types, String key) {
        return OPENAI_ANY_KEYS.contains(key)
                || types.stream().anyMatch(type -> OPENAI_TYPE_KEYS.getOrDefault(type, Set.of()).contains(key));
    }

    /** Whether the strict mode takes the value of a keyword; {@code level} counts the objects around it. */
    private static boolean isStrictValue(
            String key, JsonValue value, JsonValue.JsonObject definitions, int level) {
        return switch (key) {
            case "enum" ->
                    value instanceof JsonValue.JsonArray values
                            && !values.elements().isEmpty()
                            && values.elements().stream()
                                    .noneMatch(v -> v.asObject().isPresent() || v.asArray().isPresent());
            case "format" -> value.asString().filter(OPENAI_STRICT_FORMATS::contains).isPresent();
            case "pattern" -> value.asString().filter(p -> !LOOKAROUND.matcher(p).find()).isPresent();
            case "items" -> isStrictNode(value, definitions, level);
            case "anyOf" ->
                    value instanceof JsonValue.JsonArray branches
                            && !branches.elements().isEmpty()
                            && branches.elements().stream().allMatch(b -> isStrictNode(b, definitions, level));
            case "properties" ->
                    value instanceof JsonValue.JsonObject props
                            && props.fields().values().stream().allMatch(p -> isStrictNode(p, definitions, level));
            case "$defs" ->
                    value instanceof JsonValue.JsonObject defs
                            && defs.fields().values().stream().allMatch(d -> isStrictNode(d, definitions, 0));
            default -> true;
        };
    }

    /** Whether an object is closed and requires exactly the properties it has. */
    private static boolean isStrictObject(JsonValue.JsonObject obj) {
        Optional<JsonValue.JsonObject> props = obj.getObject("properties");
        if (props.isEmpty() || obj.getBoolean("additionalProperties").orElse(true)) {
            return false;
        }
        Set<String> names = props.get().fields().keySet();
        JsonValue required = obj.get("required");
        if (required == null) {
            return names.isEmpty();
        }
        if (!(required instanceof JsonValue.JsonArray list) || list.elements().size() != names.size()) {
            return false;
        }
        Set<String> distinct = new HashSet<>();
        list.elements().forEach(name -> name.asString().ifPresent(distinct::add));
        return distinct.equals(names);
    }

    /** Whether a {@code $ref} is the root or a definition of the root, by its name as written. */
    private static boolean isStrictRef(JsonValue ref, JsonValue.JsonObject definitions) {
        String target = ref.asString().orElse("");
        if (!target.startsWith(DEFS_PREFIX)) {
            return target.equals("#");
        }
        String name = target.substring(DEFS_PREFIX.length());
        return name.indexOf('/') < 0 && name.indexOf('~') < 0 && definitions.containsKey(name);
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
