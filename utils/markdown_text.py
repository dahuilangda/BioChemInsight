from __future__ import annotations

import re

TAG = re.compile(r'</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>')


def strip_html_tags(text, replacement=' '):
    return TAG.sub(replacement, str(text or ''))
