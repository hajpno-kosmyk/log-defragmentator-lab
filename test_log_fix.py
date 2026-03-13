import unittest
import json
from log_fix import try_fix_json

class TestTryFixJson(unittest.TestCase):
    def test_no_fixes_needed(self):
        """Test that valid JSON remains unchanged."""
        content = '{"sender_name": "Alice", "timestamp_ms": 123, "content": "Hello"}'
        fixed, fixes = try_fix_json(content)
        self.assertEqual(fixed, content)
        self.assertEqual(fixes, [])

    def test_fix_missing_comma(self):
        """Test fixing missing comma between objects."""
        content = '{"messages": [{"timestamp_ms": 123\n "sender_name": "Alice"}]}'
        expected = '{"messages": [{"timestamp_ms": 123,\n "sender_name": "Alice"}]}'
        fixed, fixes = try_fix_json(content)
        self.assertIn("Added missing comma before sender_name", fixes)
        self.assertEqual(fixed, expected)
        # Verify it's now valid JSON
        json.loads(fixed)

    def test_fix_truncated_message(self):
        """Test fixing truncated message objects."""
        # The pattern expects: (\{\s*"sender_name":\s*"[^"]*",\s*"timestamp_ms":\s*\d+)\s*"sender_name"
        content = '{"messages": [\n  {\n    "sender_name": "Alice",\n    "timestamp_ms": 123 "sender_name": "Bob"\n  }\n]}'
        fixed, fixes = try_fix_json(content)
        self.assertIn("Fixed truncated message object", fixes)
        self.assertIn('"content": ""', fixed)
        self.assertIn('"is_geoblocked_for_viewer": false', fixed)
        # Verify it's now valid JSON
        json.loads(fixed)

    def test_fix_trailing_comma(self):
        """Test removing trailing commas."""
        content = '{"a": 1,}'
        expected = '{"a": 1}'
        fixed, fixes = try_fix_json(content)
        self.assertIn("Removed trailing commas", fixes)
        self.assertEqual(fixed, expected)

        content = '[1, 2, ]'
        expected = '[1, 2 ]'
        fixed, fixes = try_fix_json(content)
        self.assertIn("Removed trailing commas", fixes)
        self.assertEqual(fixed, expected)
        # Verify it's now valid JSON
        json.loads(fixed)

    def test_fix_unescaped_newline(self):
        """Test escaping newlines in content strings."""
        content = '{"content": "line 1\nline 2"}'
        expected = '{"content": "line 1\\nline 2"}'
        fixed, fixes = try_fix_json(content)
        self.assertIn("Escaped newlines in content", fixes)
        self.assertEqual(fixed, expected)
        # Verify it's now valid JSON
        json.loads(fixed)

    def test_multiple_fixes(self):
        """Test applying multiple different fixes to one string."""
        content = '{"messages": [{"timestamp_ms": 123\n "sender_name": "Alice", "content": "hi\nthere"},]}'
        fixed, fixes = try_fix_json(content)
        self.assertIn("Added missing comma before sender_name", fixes)
        self.assertIn("Escaped newlines in content", fixes)
        self.assertIn("Removed trailing commas", fixes)
        # Verify it's now valid JSON
        json.loads(fixed)

if __name__ == "__main__":
    unittest.main()
