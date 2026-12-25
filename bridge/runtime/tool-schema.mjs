import path from "node:path";

function validateClientMcpToolCall(tools, toolName, input = {}) {
  if (typeof toolName !== "string" || !toolName.trim()) {
    return "Missing MCP tool name.";
  }
  const tool = Array.isArray(tools) ? tools.find((candidate) => candidate && candidate.name === toolName) : null;
  if (!tool) {
    return `Unknown client MCP forwarding tool: ${toolName}`;
  }
  const schema = canonicalJsonSchema(tool.inputSchema && typeof tool.inputSchema === "object" ? tool.inputSchema : {});
  const args = input && typeof input === "object" && !Array.isArray(input) ? input : {};
  return validateJsonSchemaValue(args, schema, toolName, schema);
}

function validateJsonSchemaValue(value, schema, path, rootSchema = schema, seenRefs = new Set()) {
  if (schema === true) return null;
  if (schema === false) return `Invalid value for ${path}: schema disallows value`;
  schema = canonicalJsonSchema(schema);
  const root = canonicalJsonSchema(rootSchema || schema);
  if (schema === true) return null;
  if (schema === false) return `Invalid value for ${path}: schema disallows value`;
  if (!schema || typeof schema !== "object" || Array.isArray(schema)) return null;
  const reference = schemaReferenceTarget(schema, root, seenRefs);
  if (reference) return validateJsonSchemaValue(value, reference.schema, path, root, reference.seenRefs);

  if (Object.prototype.hasOwnProperty.call(schema, "const") && !jsonValuesEqual(value, schema.const)) {
    return `Invalid value for ${path}: expected constant ${JSON.stringify(schema.const)}`;
  }
  if (Array.isArray(schema.enum) && !schema.enum.some((candidate) => jsonValuesEqual(candidate, value))) {
    return `Invalid value for ${path}: expected one of ${schema.enum.map((item) => JSON.stringify(item)).join(", ")}`;
  }

  const anyOf = Array.isArray(schema.anyOf) ? schema.anyOf : [];
  if (anyOf.length && !anyOf.some((candidate) => validateJsonSchemaValue(value, candidate, path, root, new Set(seenRefs)) === null)) {
    return `Invalid value for ${path}: did not match any allowed schema`;
  }
  const oneOf = Array.isArray(schema.oneOf) ? schema.oneOf : [];
  if (oneOf.length) {
    const matches = oneOf.filter((candidate) => validateJsonSchemaValue(value, candidate, path, root, new Set(seenRefs)) === null).length;
    if (matches === 0) {
      return `Invalid value for ${path}: did not match any allowed schema`;
    }
    if (matches > 1) {
      return `Invalid value for ${path}: matched more than one allowed schema`;
    }
  }
  const allOf = Array.isArray(schema.allOf) ? schema.allOf : [];
  for (const candidate of allOf) {
    const error = validateJsonSchemaValue(value, candidate, path, root, new Set(seenRefs));
    if (error) return error;
  }
  if ((isRecord(schema.not) || typeof schema.not === "boolean")
      && validateJsonSchemaValue(value, schema.not, path, root, new Set(seenRefs)) === null) {
    return `Invalid value for ${path}: matched disallowed schema`;
  }
  if (isRecord(schema.if) || typeof schema.if === "boolean") {
    const matchesIf = validateJsonSchemaValue(value, schema.if, path, root, new Set(seenRefs)) === null;
    if (matchesIf && (isRecord(schema.then) || typeof schema.then === "boolean")) {
      const error = validateJsonSchemaValue(value, schema.then, path, root, new Set(seenRefs));
      if (error) return error;
    }
    if (!matchesIf && (isRecord(schema.else) || typeof schema.else === "boolean")) {
      const error = validateJsonSchemaValue(value, schema.else, path, root, new Set(seenRefs));
      if (error) return error;
    }
  }

  if (value === null && schemaAllowsNull(schema, root, seenRefs)) return null;

  const types = schemaTypes(schema);
  if (types.length && !types.some((type) => jsonValueMatchesType(value, type))) {
    return `Invalid value for ${path}: expected ${types.join(" or ")}`;
  }
  const stringConstraintError = validateStringConstraints(value, schema, path);
  if (stringConstraintError) return stringConstraintError;
  const numberConstraintError = validateNumberConstraints(value, schema, path);
  if (numberConstraintError) return numberConstraintError;

  const objectLike = schema.properties
    || schema.patternProperties
    || schema.propertyNames
    || schema.required
    || schema.dependentRequired
    || schema.dependentSchemas
    || schema.minProperties !== undefined
    || schema.maxProperties !== undefined
    || schema.additionalProperties !== undefined
    || schema.unevaluatedProperties !== undefined
    || types.includes("object");
  if (objectLike) {
    if (!isRecord(value)) return `Invalid value for ${path}: expected object`;
    const properties = isRecord(schema.properties) ? schema.properties : {};
    const required = Array.isArray(schema.required) ? schema.required.filter((key) => typeof key === "string" && key.trim()) : [];
    const entries = Object.entries(value);
    if (Number.isInteger(schema.minProperties) && entries.length < schema.minProperties) {
      return `Invalid value for ${path}: expected at least ${schema.minProperties} propert${schema.minProperties === 1 ? "y" : "ies"}`;
    }
    if (Number.isInteger(schema.maxProperties) && entries.length > schema.maxProperties) {
      return `Invalid value for ${path}: expected at most ${schema.maxProperties} propert${schema.maxProperties === 1 ? "y" : "ies"}`;
    }
    for (const key of required) {
      if (!(key in value) || value[key] === undefined || value[key] === null) {
        return `Missing required argument for ${path}: ${key}`;
      }
    }
    if (isRecord(schema.dependentRequired)) {
      for (const [key, dependencies] of Object.entries(schema.dependentRequired)) {
        if (!Object.prototype.hasOwnProperty.call(value, key)) continue;
        if (!Array.isArray(dependencies)) continue;
        for (const dependency of dependencies) {
          if (typeof dependency !== "string" || !dependency.trim()) continue;
          if (!(dependency in value) || value[dependency] === undefined || value[dependency] === null) {
            return `Missing dependent argument for ${path}: ${dependency}`;
          }
        }
      }
    }
    if (isRecord(schema.dependentSchemas)) {
      for (const [key, dependentSchema] of Object.entries(schema.dependentSchemas)) {
        if (!Object.prototype.hasOwnProperty.call(value, key)) continue;
        const error = validateJsonSchemaValue(value, dependentSchema, path, root, new Set(seenRefs));
        if (error) return error;
      }
    }
    for (const [key, nestedValue] of entries) {
      if (isRecord(schema.propertyNames) || typeof schema.propertyNames === "boolean") {
        const error = validateJsonSchemaValue(key, schema.propertyNames, `${path} property name ${key}`, root, new Set(seenRefs));
        if (error) return error;
      }
      let validated = false;
      if (Object.prototype.hasOwnProperty.call(properties, key)) {
        const error = validateJsonSchemaValue(nestedValue, properties[key], `${path}.${key}`, root, new Set(seenRefs));
        if (error) return error;
        validated = true;
      }
      const patternSchemas = patternPropertySchemasForKey(schema, key);
      for (const patternSchema of patternSchemas) {
        const error = validateJsonSchemaValue(nestedValue, patternSchema, `${path}.${key}`, root, new Set(seenRefs));
        if (error) return error;
        validated = true;
      }
      const evaluatedByComposedSchema = schemaEvaluatesObjectProperty(schema, key, root, value, new Set(seenRefs));
      if (!validated && !evaluatedByComposedSchema && schema.additionalProperties === false) {
        return `Unexpected argument for ${path}: ${key}`;
      } else if (!validated && schema.additionalProperties === true) {
        validated = true;
      } else if (!validated && isRecord(schema.additionalProperties)) {
        const error = validateJsonSchemaValue(nestedValue, schema.additionalProperties, `${path}.${key}`, root, new Set(seenRefs));
        if (error) return error;
        validated = true;
      }
      if (!validated && !evaluatedByComposedSchema && schema.unevaluatedProperties === false) {
        return `Unexpected argument for ${path}: ${key}`;
      } else if (!validated && !evaluatedByComposedSchema && isRecord(schema.unevaluatedProperties)) {
        const error = validateJsonSchemaValue(nestedValue, schema.unevaluatedProperties, `${path}.${key}`, root, new Set(seenRefs));
        if (error) return error;
      }
    }
  }

  const arrayLike = schema.items
    || schema.prefixItems
    || schema.additionalItems !== undefined
    || schema.contains !== undefined
    || schema.minItems !== undefined
    || schema.maxItems !== undefined
    || schema.minContains !== undefined
    || schema.maxContains !== undefined
    || schema.unevaluatedItems !== undefined
    || schema.uniqueItems !== undefined
    || types.includes("array");
  if (arrayLike) {
    if (!Array.isArray(value)) return `Invalid value for ${path}: expected array`;
    if (Number.isInteger(schema.minItems) && value.length < schema.minItems) {
      return `Invalid value for ${path}: expected at least ${schema.minItems} item${schema.minItems === 1 ? "" : "s"}`;
    }
    if (Number.isInteger(schema.maxItems) && value.length > schema.maxItems) {
      return `Invalid value for ${path}: expected at most ${schema.maxItems} item${schema.maxItems === 1 ? "" : "s"}`;
    }
    if (schema.uniqueItems === true) {
      for (let left = 0; left < value.length; left += 1) {
        for (let right = left + 1; right < value.length; right += 1) {
          if (jsonValuesEqual(value[left], value[right])) {
            return `Invalid value for ${path}: expected unique items`;
          }
        }
      }
    }
    const evaluatedItems = new Set();
    if (isRecord(schema.contains) || typeof schema.contains === "boolean") {
      let matches = 0;
      for (let index = 0; index < value.length; index += 1) {
        if (validateJsonSchemaValue(value[index], schema.contains, path, root, new Set(seenRefs)) === null) {
          matches += 1;
          evaluatedItems.add(index);
        }
      }
      const minContains = Number.isInteger(schema.minContains) ? schema.minContains : 1;
      const maxContains = Number.isInteger(schema.maxContains) ? schema.maxContains : null;
      if (matches < minContains) {
        return `Invalid value for ${path}: expected at least ${minContains} matching item${minContains === 1 ? "" : "s"}`;
      }
      if (maxContains !== null && matches > maxContains) {
        return `Invalid value for ${path}: expected at most ${maxContains} matching item${maxContains === 1 ? "" : "s"}`;
      }
    }
    const prefixItems = Array.isArray(schema.prefixItems)
      ? schema.prefixItems
      : Array.isArray(schema.items)
        ? schema.items
        : [];
    for (let index = 0; index < Math.min(prefixItems.length, value.length); index += 1) {
      const error = validateJsonSchemaValue(value[index], prefixItems[index], `${path}[${index}]`, root, new Set(seenRefs));
      if (error) return error;
      evaluatedItems.add(index);
    }
    if (schema.additionalItems === false && value.length > prefixItems.length) {
      return `Unexpected array item for ${path}: ${prefixItems.length}`;
    }
    if (schema.additionalItems === true) {
      for (let index = prefixItems.length; index < value.length; index += 1) {
        evaluatedItems.add(index);
      }
    }
    if (isRecord(schema.additionalItems)) {
      for (let index = prefixItems.length; index < value.length; index += 1) {
        const error = validateJsonSchemaValue(value[index], schema.additionalItems, `${path}[${index}]`, root, new Set(seenRefs));
        if (error) return error;
        evaluatedItems.add(index);
      }
    }
    if (schema.items === false && value.length > prefixItems.length) {
      return `Unexpected array item for ${path}: ${prefixItems.length}`;
    }
    if (schema.items === true) {
      for (let index = prefixItems.length; index < value.length; index += 1) {
        evaluatedItems.add(index);
      }
    }
    if (!Array.isArray(schema.items) && isRecord(schema.items)) {
      for (let index = prefixItems.length; index < value.length; index += 1) {
        const error = validateJsonSchemaValue(value[index], schema.items, `${path}[${index}]`, root, new Set(seenRefs));
        if (error) return error;
        evaluatedItems.add(index);
      }
    }
    if (schema.unevaluatedItems === false) {
      const unevaluatedIndex = value.findIndex((_item, index) => !evaluatedItems.has(index));
      if (unevaluatedIndex >= 0) {
        return `Unexpected array item for ${path}: ${unevaluatedIndex}`;
      }
    }
    if (isRecord(schema.unevaluatedItems)) {
      for (let index = 0; index < value.length; index += 1) {
        if (evaluatedItems.has(index)) continue;
        const error = validateJsonSchemaValue(value[index], schema.unevaluatedItems, `${path}[${index}]`, root, new Set(seenRefs));
        if (error) return error;
      }
    }
  }

  return null;
}

function canonicalJsonSchema(schema) {
  let current = schema;
  const visited = new Set();
  while (isRecord(current)) {
    if (schemaHasStructuralKeyword(current)) return current;
    if (visited.has(current)) return current;
    visited.add(current);
    const wrapped = ["schema", "json_schema", "input_schema", "inputSchema"].map((key) => current[key]).find(isRecord);
    if (!wrapped) return current;
    current = wrapped;
  }
  return current;
}

function schemaHasStructuralKeyword(schema) {
  return [
    "$defs",
    "$ref",
    "additionalProperties",
    "additionalItems",
    "allOf",
    "anyOf",
    "const",
    "contains",
    "definitions",
    "else",
    "enum",
    "if",
    "items",
    "maxContains",
    "maxItems",
    "maxProperties",
    "minContains",
    "minItems",
    "minProperties",
    "not",
    "oneOf",
    "patternProperties",
    "prefixItems",
    "properties",
    "propertyNames",
    "required",
    "then",
    "dependentRequired",
    "dependentSchemas",
    "type",
    "unevaluatedItems",
    "unevaluatedProperties",
    "uniqueItems"
  ].some((key) => Object.prototype.hasOwnProperty.call(schema, key));
}

function schemaReferenceTarget(schema, rootSchema, seenRefs = new Set()) {
  if (!isRecord(schema) || typeof schema.$ref !== "string") return null;
  const ref = schema.$ref.trim();
  if (!ref.startsWith("#") || seenRefs.has(ref)) return null;
  const target = jsonPointerTarget(rootSchema, ref);
  if (!isRecord(target)) return null;
  const nextSeenRefs = new Set(seenRefs);
  nextSeenRefs.add(ref);
  return { schema: target, seenRefs: nextSeenRefs };
}

function jsonPointerTarget(root, ref) {
  if (ref === "#") return root;
  if (!ref.startsWith("#/")) return null;
  let pointer = ref.slice(1);
  try {
    pointer = decodeURIComponent(pointer);
  } catch {}
  let target = root;
  for (const rawSegment of pointer.slice(1).split("/")) {
    const segment = decodeJsonPointerSegment(rawSegment);
    if (Array.isArray(target) && /^\d+$/.test(segment)) {
      target = target[Number(segment)];
    } else if (isRecord(target) && Object.prototype.hasOwnProperty.call(target, segment)) {
      target = target[segment];
    } else {
      return null;
    }
  }
  return target;
}

function decodeJsonPointerSegment(segment) {
  return segment.replace(/~1/g, "/").replace(/~0/g, "~");
}

function schemaTypes(schema) {
  if (typeof schema.type === "string") return [schema.type];
  if (Array.isArray(schema.type)) return schema.type.filter((type) => typeof type === "string");
  return [];
}

function schemaAllowsNull(schema, rootSchema = schema, seenRefs = new Set()) {
  schema = canonicalJsonSchema(schema);
  if (!isRecord(schema)) return false;
  const root = canonicalJsonSchema(rootSchema || schema);
  const reference = schemaReferenceTarget(schema, root, seenRefs);
  if (reference) return schemaAllowsNull(reference.schema, root, reference.seenRefs);
  if (schema?.nullable === true) return true;
  if (schemaTypes(schema).includes("null")) return true;
  for (const key of ["anyOf", "oneOf"]) {
    const variants = Array.isArray(schema[key]) ? schema[key] : [];
    if (variants.some((candidate) => candidate && typeof candidate === "object" && schemaAllowsNull(candidate, root, new Set(seenRefs)))) {
      return true;
    }
  }
  return false;
}

function validateStringConstraints(value, schema, path) {
  if (typeof value !== "string") return null;
  const length = [...value].length;
  if (Number.isInteger(schema.minLength) && length < schema.minLength) {
    return `Invalid value for ${path}: expected at least ${schema.minLength} character(s)`;
  }
  if (Number.isInteger(schema.maxLength) && length > schema.maxLength) {
    return `Invalid value for ${path}: expected at most ${schema.maxLength} character(s)`;
  }
  if (typeof schema.pattern === "string" && schema.pattern) {
    try {
      if (!new RegExp(schema.pattern).test(value)) {
        return `Invalid value for ${path}: expected to match pattern ${schema.pattern}`;
      }
    } catch {}
  }
  return null;
}

function validateNumberConstraints(value, schema, path) {
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  if (typeof schema.minimum === "number" && value < schema.minimum) {
    return `Invalid value for ${path}: expected >= ${schema.minimum}`;
  }
  if (typeof schema.maximum === "number" && value > schema.maximum) {
    return `Invalid value for ${path}: expected <= ${schema.maximum}`;
  }
  if (typeof schema.exclusiveMinimum === "number" && value <= schema.exclusiveMinimum) {
    return `Invalid value for ${path}: expected > ${schema.exclusiveMinimum}`;
  }
  if (schema.exclusiveMinimum === true && typeof schema.minimum === "number" && value <= schema.minimum) {
    return `Invalid value for ${path}: expected > ${schema.minimum}`;
  }
  if (typeof schema.exclusiveMaximum === "number" && value >= schema.exclusiveMaximum) {
    return `Invalid value for ${path}: expected < ${schema.exclusiveMaximum}`;
  }
  if (schema.exclusiveMaximum === true && typeof schema.maximum === "number" && value >= schema.maximum) {
    return `Invalid value for ${path}: expected < ${schema.maximum}`;
  }
  if (typeof schema.multipleOf === "number" && schema.multipleOf > 0) {
    const quotient = value / schema.multipleOf;
    if (Math.abs(quotient - Math.round(quotient)) > Number.EPSILON * 100) {
      return `Invalid value for ${path}: expected a multiple of ${schema.multipleOf}`;
    }
  }
  return null;
}

function patternPropertySchemasForKey(schema, key) {
  if (!isRecord(schema.patternProperties)) return [];
  const output = [];
  for (const [pattern, patternSchema] of Object.entries(schema.patternProperties)) {
    if (!isRecord(patternSchema) && typeof patternSchema !== "boolean") continue;
    try {
      if (new RegExp(pattern).test(key)) output.push(patternSchema);
    } catch {}
  }
  return output;
}

function schemaEvaluatesObjectProperty(schema, key, rootSchema, value, seenRefs = new Set()) {
  schema = canonicalJsonSchema(schema);
  if (!schema || typeof schema !== "object" || Array.isArray(schema)) return false;
  const reference = schemaReferenceTarget(schema, rootSchema, seenRefs);
  if (reference) return schemaEvaluatesObjectProperty(reference.schema, key, rootSchema, value, reference.seenRefs);
  if (isRecord(schema.properties) && Object.prototype.hasOwnProperty.call(schema.properties, key)) return true;
  if (patternPropertySchemasForKey(schema, key).length > 0) return true;
  if (schema.additionalProperties === true || isRecord(schema.additionalProperties)) return true;
  if (isRecord(schema.dependentSchemas) && isRecord(value)) {
    for (const [dependency, dependentSchema] of Object.entries(schema.dependentSchemas)) {
      if (!Object.prototype.hasOwnProperty.call(value, dependency)) continue;
      if (schemaEvaluatesObjectProperty(dependentSchema, key, rootSchema, value, new Set(seenRefs))) return true;
    }
  }
  if (Array.isArray(schema.allOf)) {
    if (schema.allOf.some((candidate) => schemaEvaluatesObjectProperty(candidate, key, rootSchema, value, new Set(seenRefs)))) return true;
  }
  for (const keyword of ["anyOf", "oneOf"]) {
    if (!Array.isArray(schema[keyword])) continue;
    for (const candidate of schema[keyword]) {
      if (validateJsonSchemaValue(value, candidate, "$", rootSchema, new Set(seenRefs)) !== null) continue;
      if (schemaEvaluatesObjectProperty(candidate, key, rootSchema, value, new Set(seenRefs))) return true;
    }
  }
  if (isRecord(schema.if) || typeof schema.if === "boolean") {
    const matchesIf = validateJsonSchemaValue(value, schema.if, "$", rootSchema, new Set(seenRefs)) === null;
    if (matchesIf && schemaEvaluatesObjectProperty(schema.if, key, rootSchema, value, new Set(seenRefs))) return true;
    const branch = matchesIf ? schema.then : schema.else;
    if ((isRecord(branch) || typeof branch === "boolean")
        && schemaEvaluatesObjectProperty(branch, key, rootSchema, value, new Set(seenRefs))) {
      return true;
    }
  }
  return false;
}

function jsonValueMatchesType(value, type) {
  switch (type) {
    case "string":
      return typeof value === "string";
    case "number":
      return typeof value === "number" && Number.isFinite(value);
    case "integer":
      return Number.isInteger(value);
    case "boolean":
      return typeof value === "boolean";
    case "array":
      return Array.isArray(value);
    case "object":
      return isRecord(value);
    case "null":
      return value === null;
    default:
      return true;
  }
}

function jsonValuesEqual(left, right) {
  if (Object.is(left, right)) return true;
  return stableJson(left) === stableJson(right);
}

function isRecord(value) {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function stableJson(value) {
  return JSON.stringify(sortJson(value));
}

function sortJson(value) {
  if (Array.isArray(value)) return value.map(sortJson);
  if (!isRecord(value)) return value;
  return Object.fromEntries(Object.keys(value).sort().map((key) => [key, sortJson(value[key])]));
}

export {
  canonicalJsonSchema,
  decodeJsonPointerSegment,
  isRecord,
  jsonPointerTarget,
  jsonValueMatchesType,
  jsonValuesEqual,
  patternPropertySchemasForKey,
  schemaAllowsNull,
  schemaEvaluatesObjectProperty,
  schemaHasStructuralKeyword,
  schemaReferenceTarget,
  schemaTypes,
  sortJson,
  stableJson,
  validateClientMcpToolCall,
  validateJsonSchemaValue,
  validateNumberConstraints,
  validateStringConstraints,
};
