package io.descoped.llm.client.schema;

import static io.descoped.llm.client.internal.CodePointOrder.CODE_POINT_ORDER;

import io.descoped.llm.client.error.LlmProviderError;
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
import java.util.stream.Stream;

/**
 * Cross-provider JSON Schema dialect validator ({@code spec/v0.3.md} §5.2) and OpenAI strict tool
 * schema predicate ({@code spec/v0.3.md} §5.3).
 */
public final class SchemaValidator {
    /** The string formats OpenAI, Anthropic and Gemini all take. */
    private static final Set<String> ALLOWED_FORMATS =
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

    private static final Set<String> ANNOTATIONS =
            Set.of("title", "description", "default", "examples");

    /** The keywords only the root of a dialect schema has, beside those of an object. */
    private static final Set<String> DIALECT_ROOT_KEYS =
            Set.of("$defs", "definitions", "$schema", "$id");

    /** The keywords the dialect allows on a node of each type, besides those of any type. */
    private static final Map<String, Set<String>> DIALECT_TYPE_KEYS =
            Map.of(
                    "object", Set.of("properties", "required", "additionalProperties"),
                    "array", Set.of("items", "minItems"),
                    "string", Set.of("minLength", "maxLength", "pattern", "format"));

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

    /** A definition name that OpenAI and Anthropic find as a {@code $ref} writes it. */
    private static final Pattern DEFINITION_NAME = Pattern.compile("[A-Za-z0-9._-]+");

    /** An escape in a {@code pattern}, and a character class in one without its escapes. */
    private static final Pattern ESCAPE = Pattern.compile("\\\\(.)", Pattern.DOTALL);

    private static final Pattern CHARACTER_CLASS = Pattern.compile("\\[[^\\]]*\\]?");
    private static final Pattern LOOKAROUND = Pattern.compile("\\(\\?<?[=!]");
    private static final Pattern SPECIAL_GROUP = Pattern.compile("\\(\\?(?!:)");
    private static final String DEFS_PREFIX = "#/$defs/";
    private static final String DEFINITIONS_PREFIX = "#/definitions/";

    private SchemaValidator() {}

    /**
     * Checks a schema meant for several providers against the JSON Schema subset that OpenAI,
     * Anthropic and Gemini all take, without changing it. No call runs it.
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

        return walkDialect(schema, "", defs);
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
        try {
            return isStrictNode(root, root.getObject("$defs").orElse(JsonValue.emptyObject()), 0);
        } catch (StackOverflowError _) {
            throw new LlmProviderError.Configuration("a tool schema is nested too deeply")
                    .toException();
        }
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
        Optional<List<String>> named = nodeTypes(obj);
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
                                        && isStrictValue(field.getKey(), field.getValue(), types, definitions, own));
    }

    /** The types a node names, none when it has no {@code type}; empty for a {@code type} that is not one. */
    private static Optional<List<String>> nodeTypes(JsonValue.JsonObject node) {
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
            String key, JsonValue value, List<String> types, JsonValue.JsonObject definitions, int level) {
        return switch (key) {
            case "enum" -> isPlainEnum(value, types);
            case "const" -> isPlainValue(value, types);
            case "format" -> value.asString().filter(ALLOWED_FORMATS::contains).isPresent();
            case "pattern" -> isStrictPattern(value);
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

    /** Whether OpenAI's strict mode takes a {@code pattern} ({@code spec/v0.3.md} §5.3). */
    private static boolean isStrictPattern(JsonValue value) {
        return value.asString()
                .filter(p -> !escapes(p, "bBk123456789") && !LOOKAROUND.matcher(groups(p)).find())
                .isPresent();
    }

    /** Whether OpenAI, Anthropic and Gemini all take a {@code pattern} ({@code spec/v0.3.md} §5.2). */
    private static boolean isDialectPattern(JsonValue value) {
        return isStrictPattern(value)
                && value.asString()
                        .filter(p -> !escapes(p, "pP") && !SPECIAL_GROUP.matcher(groups(p)).find())
                        .isPresent();
    }

    /** Whether a {@code pattern} escapes one of the characters. */
    private static boolean escapes(String pattern, String characters) {
        return ESCAPE.matcher(pattern).results().anyMatch(escape -> characters.contains(escape.group(1)));
    }

    /** A {@code pattern} with an {@code x} for each escape and character class, which leaves the groups. */
    private static String groups(String pattern) {
        return CHARACTER_CLASS.matcher(ESCAPE.matcher(pattern).replaceAll("x")).replaceAll("x");
    }

    /** Whether a value is a string, number, boolean or {@code null}, and of one of {@code types} if there are any. */
    private static boolean isPlainValue(JsonValue value, List<String> types) {
        return switch (value) {
            case JsonValue.JsonObject _, JsonValue.JsonArray _ -> false;
            case JsonValue.JsonString _ -> types.isEmpty() || types.contains("string");
            case JsonValue.JsonBool _ -> types.isEmpty() || types.contains("boolean");
            case JsonValue.JsonNull _ -> types.isEmpty() || types.contains("null");
            case JsonValue.JsonNumber n ->
                    types.isEmpty()
                            || types.contains("number")
                            || types.contains("integer") && isWhole(n);
        };
    }

    private static boolean isWhole(JsonValue.JsonNumber number) {
        double value = number.doubleValue();
        return value == Math.rint(value);
    }

    private static boolean isPlainEnum(JsonValue value, List<String> types) {
        return value instanceof JsonValue.JsonArray(var values)
                && !values.isEmpty()
                && values.stream().allMatch(v -> isPlainValue(v, types));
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
        return DEFINITION_NAME.matcher(name).matches() && definitions.containsKey(name);
    }

    private static Optional<DialectViolation> walkDialect(
            JsonValue node, String path, TreeMap<String, JsonValue> defs) {
        Optional<JsonValue.JsonObject> objOpt = node.asObject();
        if (objOpt.isEmpty()) {
            return Optional.of(new DialectViolation(path, "schema node must be an object"));
        }
        JsonValue.JsonObject obj = objOpt.get();

        Optional<String> refused = nodeViolation(obj, path.isEmpty(), defs);
        if (refused.isPresent()) {
            return Optional.of(new DialectViolation(path, refused.get()));
        }

        Optional<JsonValue.JsonObject> propsOpt = obj.getObject("properties");
        if (propsOpt.isPresent()) {
            String propsBase = childPointer(path, "properties");
            for (Map.Entry<String, JsonValue> entry : byCodePoint(propsOpt.get()).entrySet()) {
                Optional<DialectViolation> childErr =
                        walkDialect(
                                entry.getValue(),
                                childPointer(propsBase, entry.getKey()),
                                defs);
                if (childErr.isPresent()) {
                    return childErr;
                }
            }
        }

        JsonValue items = obj.get("items");
        if (items != null) {
            Optional<DialectViolation> itemsErr =
                    walkDialect(items, childPointer(path, "items"), defs);
            if (itemsErr.isPresent()) {
                return itemsErr;
            }
        }

        Optional<JsonValue.JsonArray> anyOfOpt = obj.getArray("anyOf");
        if (anyOfOpt.isPresent()) {
            List<JsonValue> branches = anyOfOpt.get().elements();
            String anyOfBase = childPointer(path, "anyOf");
            for (int i = 0; i < branches.size(); i++) {
                Optional<DialectViolation> branchErr =
                        walkDialect(
                                branches.get(i),
                                childPointer(anyOfBase, Integer.toString(i)),
                                defs);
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
                                        defs);
                        if (defErr.isPresent()) {
                            return defErr;
                        }
                    }
                }
            }
        }

        return Optional.empty();
    }

    /** What the dialect refuses in a node's own keywords, without the schemas below it. */
    private static Optional<String> nodeViolation(
            JsonValue.JsonObject obj, boolean isRoot, Map<String, JsonValue> defs) {
        if (isRoot && !"object".equals(obj.getString("type").orElse(null))) {
            return Optional.of("the root must be an object schema with type 'object'");
        }
        Optional<String> invalid =
                (isRoot ? rootViolation(obj) : Optional.<String>empty()).or(() -> annotationViolation(obj));
        if (invalid.isPresent()) {
            return invalid;
        }
        List<String> keys =
                byCodePoint(obj).keySet().stream()
                        .filter(key -> !(isRoot && DIALECT_ROOT_KEYS.contains(key)))
                        .toList();
        JsonValue ref = obj.get("$ref");
        if (ref != null) {
            return keys.stream()
                    .filter(key -> !key.equals("$ref"))
                    .findFirst()
                    .map(key -> "keyword '" + key + "' is not allowed beside $ref")
                    .or(() -> refViolation(ref, defs));
        }
        JsonValue anyOf = obj.get("anyOf");
        if (anyOf != null) {
            boolean hasBranches = anyOf instanceof JsonValue.JsonArray(var branches) && !branches.isEmpty();
            return keys.stream()
                    .filter(key -> !key.equals("anyOf") && !ANNOTATIONS.contains(key))
                    .findFirst()
                    .map(key -> "keyword '" + key + "' is not allowed beside anyOf")
                    .or(() -> refuseUnless(hasBranches, "anyOf must be a non-empty list of schemas"));
        }
        Optional<List<String>> named = nodeTypes(obj);
        if (named.isEmpty()) {
            return Optional.of("type must be a JSON Schema type or a list of them without a repeat");
        }
        List<String> types = named.get();
        return keys.stream()
                .filter(key -> !isDialectKeyword(types, key))
                .findFirst()
                .map(key -> "keyword '" + key + "' is not allowed here in cross-provider dialect")
                .or(() -> refuseUnless(
                        !types.isEmpty() || obj.containsKey("enum"),
                        "a schema node must have a type, an enum, an anyOf or a $ref"))
                .or(() -> valuesViolation(obj, types))
                .or(() -> typedViolation(obj, types));
    }

    /** The values of the keywords that only the root has. */
    private static Optional<String> rootViolation(JsonValue.JsonObject root) {
        return Stream.of("$defs", "definitions")
                .filter(key -> root.containsKey(key) && root.getObject(key).isEmpty())
                .findFirst()
                .map(key -> key + " must be a JSON object of schemas")
                .or(() -> firstNotString(root, "$schema", "$id"));
    }

    /** The values of the annotations; a {@code default} is any value. */
    private static Optional<String> annotationViolation(JsonValue.JsonObject obj) {
        return firstNotString(obj, "title", "description")
                .or(() -> refuseUnless(
                        !obj.containsKey("examples") || obj.getArray("examples").isPresent(),
                        "examples must be a list"));
    }

    private static Optional<String> firstNotString(JsonValue.JsonObject obj, String... keys) {
        return Stream.of(keys)
                .filter(key -> obj.containsKey(key) && obj.getString(key).isEmpty())
                .findFirst()
                .map(key -> key + " must be a string");
    }

    private static Optional<String> refuseUnless(boolean holds, String reason) {
        return holds ? Optional.empty() : Optional.of(reason);
    }

    private static boolean isDialectKeyword(List<String> types, String key) {
        return ANNOTATIONS.contains(key)
                || key.equals("type")
                || key.equals("enum")
                || key.equals("const")
                || types.stream().anyMatch(type -> DIALECT_TYPE_KEYS.getOrDefault(type, Set.of()).contains(key));
    }

    /** A {@code $ref} names a definition of the root, by a name every vendor finds. */
    private static Optional<String> refViolation(JsonValue ref, Map<String, JsonValue> defs) {
        Optional<String> text = ref.asString();
        if (text.isEmpty()) {
            return Optional.of("$ref must be a string");
        }
        String target = text.get();
        Optional<String> prefix =
                List.of(DEFS_PREFIX, DEFINITIONS_PREFIX).stream().filter(target::startsWith).findFirst();
        if (prefix.isEmpty()) {
            return Optional.of(
                    "$ref '" + target + "' must name a definition of the root, as #/$defs/<name>");
        }
        if (!DEFINITION_NAME.matcher(target.substring(prefix.get().length())).matches()) {
            return Optional.of(
                    "the name in $ref '" + target
                            + "' must have only ASCII letters, digits, '.', '_' and '-'");
        }
        return refuseUnless(defs.containsKey(target), "unresolved internal $ref '" + target + "'");
    }

    /** The values of {@code enum} and {@code const}, and the one type they have beside them. */
    private static Optional<String> valuesViolation(JsonValue.JsonObject obj, List<String> types) {
        JsonValue values = obj.get("enum");
        JsonValue constant = obj.get("const");
        if (values == null && constant == null) {
            return Optional.empty();
        }
        if (obj.getArray("type").isPresent()) {
            return Optional.of(
                    "enum and const take one type beside them, not a list; use anyOf for a value that may be null");
        }
        if (values != null && !isPlainEnum(values, types)) {
            return Optional.of(
                    "enum must be a non-empty list of strings, numbers, booleans and null, each of the node's type");
        }
        return refuseUnless(
                constant == null || !types.isEmpty() && isPlainValue(constant, types),
                "const must be a string, number, boolean or null of the type beside it");
    }

    /** What an object, an array and a string must have, and the values of their keywords. */
    private static Optional<String> typedViolation(JsonValue.JsonObject obj, List<String> types) {
        boolean isObject = types.contains("object");
        boolean isArray = types.contains("array");
        if (isObject && isArray) {
            return Optional.of("a type list must not hold both object and array");
        }
        if (isObject && !isStrictObject(obj)) {
            return Optional.of(
                    "object schema must have additionalProperties: false, properties, "
                            + "and each of them once in required");
        }
        if (isArray && !obj.containsKey("items")) {
            return Optional.of("array schema must have items");
        }
        if (obj.containsKey("minItems")
                && obj.getLong("minItems").filter(n -> n == 0L || n == 1L).isEmpty()) {
            return Optional.of("minItems must be 0 or 1 in cross-provider dialect");
        }
        for (String key : List.of("minLength", "maxLength")) {
            if (obj.containsKey(key) && obj.getLong(key).filter(n -> n >= 0).isEmpty()) {
                return Optional.of(key + " must be a whole number of 0 or more");
            }
        }
        JsonValue format = obj.get("format");
        if (format != null && format.asString().filter(ALLOWED_FORMATS::contains).isEmpty()) {
            return Optional.of("unsupported string format " + format);
        }
        JsonValue pattern = obj.get("pattern");
        return refuseUnless(
                pattern == null || isDialectPattern(pattern),
                "pattern must be a string without a word boundary, a backreference, "
                        + "a Unicode property and any (? but (?:");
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
}
