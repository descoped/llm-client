#!/usr/bin/env python3
"""Checks the Markdown of a docs/ folder that a krantho site shows, as GitHub and the site will read it.

- Every relative link leads to a file, and a link to a section names an id GitHub gives a heading of that file.
- Every document starts with front matter holding title and description (order is reported when missing), then its
  own `# Title`.
- Lines are at most 120 characters, except a row of a table and a line inside a code block.
- No trailing space, no tab, no code fence left open.

Usage: check-md.py <docs folder> [--width N]
Exit status 0 when nothing is wrong, 1 otherwise.
"""
import glob
import os
import re
import sys

args = [a for a in sys.argv[1:] if not a.startswith('--')]
if not args:
    sys.exit(__doc__)
root = args[0]
WIDTH = int(sys.argv[sys.argv.index('--width') + 1]) if '--width' in sys.argv else 120


def slug(text):
    """The id GitHub gives a heading (github-slugger, for the headings docs hold)."""
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text).replace('`', '').replace('**', '')
    text = re.sub(r'(?<![\w*])\*([^*]+)\*(?![\w*])', r'\1', text)
    return re.sub(r'[^\w\- ]', '', text.strip().lower()).replace(' ', '-')


def split_front_matter(text):
    if not text.startswith('---\n'):
        return None, text, 0
    end = text.find('\n---\n', 4)
    if end < 0:
        return None, text, 0
    head = text[4:end]
    keys = set(re.findall(r'^([\w-]+):', head, re.M))
    return keys, text[end + 5:], head.count('\n') + 2


files = sorted(glob.glob(os.path.join(root, '**', '*.md'), recursive=True))
ids, bodies, problems, links = {}, {}, 0, 0


def report(message):
    global problems
    problems += 1
    print(message)


for path in files:
    keys, body, offset = split_front_matter(open(path, encoding='utf-8').read())
    if keys is None:
        report('no front matter: %s' % path)
    else:
        for key in ('title', 'description'):
            if key not in keys:
                report('front matter without %s: %s' % (key, path))
        if 'order' not in keys:
            print('note: front matter without order (sorted by title): %s' % path)
    if not body.lstrip('\n').startswith('# '):
        report('no # Title after the front matter: %s' % path)
    seen, found, fence, lines = {}, set(), False, []
    for n, line in enumerate(body.split('\n'), 1 + offset):
        if line.lstrip().startswith('```'):
            fence = not fence
            continue
        if fence:
            continue
        lines.append((n, line))
        m = re.match(r'^(#+) (.+)$', line)
        if m:
            s = slug(m.group(2))
            k = seen.get(s, 0)
            seen[s] = k + 1
            found.add(s if not k else '%s-%d' % (s, k))
    if fence:
        report('code fence left open: %s' % path)
    ids[os.path.normpath(path)] = found
    bodies[path] = lines

def headings_of(resolved):
    """The heading ids of a Markdown file: from the pages read above, or computed for a file outside the folder
    (a link into spec/ or a README)."""
    if resolved not in ids:
        found, seen, fence = set(), {}, False
        for line in open(resolved, encoding='utf-8').read().split('\n'):
            if line.lstrip().startswith('```'):
                fence = not fence
                continue
            m = None if fence else re.match(r'^(#+) (.+)$', line)
            if m:
                s = slug(m.group(2))
                k = seen.get(s, 0)
                seen[s] = k + 1
                found.add(s if not k else '%s-%d' % (s, k))
        ids[resolved] = found
    return ids[resolved]


for path in files:
    prose = '\n'.join(line for _, line in bodies[path])
    prose = re.sub(r'``.*?``|`[^`]*`', 'CCC', prose, flags=re.S)
    for m in re.finditer(r'\]\(([^)\s]+)\)', prose):
        href = m.group(1)
        links += 1
        if re.match(r'[a-z]+:', href):
            continue
        target, _, anchor = href.partition('#')
        resolved = os.path.normpath(os.path.join(os.path.dirname(path), target)) if target else os.path.normpath(path)
        if not os.path.exists(resolved):
            report('no file: %s -> %s' % (path, href))
        elif anchor and resolved.endswith('.md') and anchor not in headings_of(resolved):
            report('no heading: %s -> %s' % (path, href))
    for n, line in bodies[path]:
        if len(line) > WIDTH and not line.lstrip().startswith('|'):
            report('long line: %s:%d (%d)' % (path, n, len(line)))
        if line != line.rstrip():
            report('trailing space: %s:%d' % (path, n))
        if '\t' in line:
            report('tab: %s:%d' % (path, n))

print('%d documents, %d links, %d problems' % (len(files), links, problems))
sys.exit(1 if problems else 0)
