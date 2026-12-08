import unittest

from astra_api.errors import APIError
from astra_api.schema import check_schema, validate


class SchemaTests(unittest.TestCase):
    def test_valid_bounded_schema(self):
        schema = {"type": "object", "properties": {
            "version": {"type": "string", "minLength": 1},
            "names": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
        }, "required": ["version"], "additionalProperties": False}
        check_schema(schema)
        validate({"version": "W000", "names": ["backbone"]}, schema)

    def test_unsupported_keyword_not_silently_ignored(self):
        for schema in ({"$ref": "#/something"}, {"oneOf": []}, {"type": [[]]},
                       {"additionalProperties": {}}, {"minLength": True}):
            with self.subTest(schema=schema), self.assertRaises(APIError):
                check_schema(schema)

    def test_types_and_enum_are_strict(self):
        for value, schema in ((True, {"type": "integer"}), (True, {"enum": [1]}),
                              ("a", {"type": "string", "minLength": 2}),
                              ({}, {"type": "object", "required": ["x"],
                                    "properties": {"x": {"type": "string"}}})):
            with self.subTest(value=value), self.assertRaises(APIError):
                validate(value, schema)


if __name__ == "__main__":
    unittest.main()
