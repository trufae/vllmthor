"""XGrammar token-triggered constraints for native Inkling tool and visible-text blocks."""

from functools import lru_cache
import json

from jsonschema import Draft202012Validator


def check_schema(schema):
    pending = [schema]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            for key in ("$ref", "$dynamicRef"):
                if key in value and not str(value[key]).startswith("#"):
                    raise ValueError("Schema references must resolve in the request")
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    Draft202012Validator.check_schema(schema)


def required_first(schema):
    properties = schema.get("properties")
    if not properties or not schema.get("required"):
        return schema
    ordered = {k: properties[k] for k in schema["required"] if k in properties}
    ordered.update(properties)
    return {**schema, "properties": ordered}


def without_root_title(schema):
    if schema is None or "title" not in schema:
        return schema
    return {key: value for key, value in schema.items() if key != "title"}


@lru_cache(maxsize=64)
def serialized_grammar(tool_schemas, answer_schema, tool_token, text_token, end_message, end_sampling,
                       preserve_required_order=False):
    rules = []
    endings = dict(type="or", elements=[dict(type="token", token=t) for t in (end_message, end_sampling)])
    schemas = json.loads(tool_schemas)
    if schemas:
        variants = []
        for name, schema in schemas.items():
            opener = '{"name":' + json.dumps(name) + ',"args":'
            variants.append(dict(type="sequence", elements=[
                dict(type="const_string", value=opener),
                dict(type="json_schema", json_schema=schema),
                dict(type="const_string", value="}")]))
        wrapper = variants[0] if len(variants) == 1 else dict(type="or", elements=variants)
        rules.append([tool_token, dict(type="sequence", elements=[wrapper, endings])])
    if answer_schema is not None:
        schema = json.loads(answer_schema)
        payload = dict(type="json_schema", json_schema=required_first(schema) if preserve_required_order else schema)
        rules.append([text_token, dict(type="sequence", elements=[payload, endings])])
    if not rules:
        raise ValueError("A token-triggered grammar needs tool schemas or a visible answer schema")
    return json.dumps(dict(type="structural_tag", format=dict(type="token_dispatch", rules=rules, loop=True)),
                      separators=(",", ":"))


def native_grammar(render, schemas, answer_schema, preserve_required_order=False):
    encode = render.encode_special
    return serialized_grammar(json.dumps(schemas, sort_keys=True),
                              None if answer_schema is None else json.dumps(answer_schema, sort_keys=True),
                              encode("<|content_invoke_tool_json|>"), encode("<|content_text|>"),
                              encode("<|end_message|>"), encode("<|content_model_end_sampling|>"), preserve_required_order)
