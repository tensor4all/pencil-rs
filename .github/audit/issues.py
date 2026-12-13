#!/usr/bin/env python3
"""Extract and file periodic audit candidates. Uses only the standard library.

extract: pull the candidate JSON block out of an audit report and validate it.
file:    match candidates against existing issues, deduplicate, apply the cap, and file
         them as GitHub issues. Only this script writes to GitHub (the LLM gets no write access).
"""

import json
import os
import re
import subprocess
import sys
import tempfile

START_FENCE = "```json"
END_FENCE = "```"
LOCATION_RE = re.compile(r"[^\s:]+:\d+(?:-\d+)?")
SEVERITIES = ("high", "medium", "low")
MAX_CANDIDATES = 5
MAX_ISSUES_PER_KIND = 3
KINDS = ("design", "ponytail")


def fail(message):
    raise SystemExit(message)


def _text(obj, key, *, max_len=None, single_line=False):
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        fail(f"{key}: must be a non-empty string")
    if max_len is not None and len(value) > max_len:
        fail(f"{key}: must be at most {max_len} characters")
    if single_line and ("\n" in value or "\r" in value):
        fail(f"{key}: must not contain line breaks")
    return value


def split_blocks(text):
    """Return each block from a ```json line to the next ``` line.

    Triple backticks in the middle of a line (e.g. inside a JSON string) are ignored.
    Unclosed blocks are discarded.
    """
    blocks = []
    current = None
    for line in text.splitlines():
        stripped = line.strip()
        if current is None:
            if stripped == START_FENCE:
                current = []
            continue
        if stripped == END_FENCE:
            blocks.append("\n".join(current))
            current = None
        else:
            current.append(line)
    return blocks


def check_location(location):
    if not isinstance(location, str) or not LOCATION_RE.fullmatch(location):
        fail(f"locations: not in 'path:start-end' form: {location!r}")
    _, start, end = parse_location(location)
    if start < 1 or end < start:
        fail(f"locations: invalid line numbers: {location!r}")


def validate_candidate(candidate):
    if not isinstance(candidate, dict):
        fail("a candidate must be an object")
    title = _text(candidate, "title", max_len=120, single_line=True)
    severity = candidate.get("severity")
    if severity not in SEVERITIES:
        fail('severity: must be one of "high", "medium", "low"')
    principle = _text(candidate, "principle")
    locations = candidate.get("locations")
    if not isinstance(locations, list) or not locations:
        fail("locations: must be a non-empty array")
    for location in locations:
        check_location(location)
    problem = _text(candidate, "problem")
    fix = _text(candidate, "fix")
    acceptance = candidate.get("acceptance")
    if not isinstance(acceptance, list) or not acceptance:
        fail("acceptance: must be a non-empty array")
    if not all(isinstance(a, str) and a.strip() for a in acceptance):
        fail("acceptance: must be an array of non-empty strings")
    related = candidate.get("related_closed", [])
    if not isinstance(related, list) or not all(
        isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in related
    ):
        fail("related_closed: must be an array of positive integers")
    return {
        "title": title,
        "severity": severity,
        "principle": principle,
        "locations": list(locations),
        "problem": problem,
        "fix": fix,
        "acceptance": list(acceptance),
        "related_closed": list(related),
    }


def extract(report_path, out_path):
    with open(report_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    blocks = split_blocks(text)
    if not blocks:
        fail("no ```json block in the report")
    try:
        data = json.loads(blocks[-1])
    except json.JSONDecodeError as e:
        fail(f"cannot parse the candidate JSON: {e}")
    if not isinstance(data, list):
        fail("candidates must be an array")
    if len(data) > MAX_CANDIDATES:
        fail(f"at most {MAX_CANDIDATES} candidates allowed, got {len(data)}")
    candidates = [validate_candidate(c) for c in data]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(candidates, f, ensure_ascii=False, indent=1)
    print(f"wrote {len(candidates)} candidates to {out_path}")


def parse_location(location):
    path, _, lines = location.rpartition(":")
    start, _, end = lines.partition("-")
    return path, int(start), int(end or start)


def overlaps(a, b):
    path_a, start_a, end_a = parse_location(a)
    path_b, start_b, end_b = parse_location(b)
    return path_a == path_b and start_a <= end_b and start_b <= end_a


def split_related_closed(numbers, states):
    """Split into numbers to cite in the body and dropped (number, reason) pairs.

    Only closed-as-completed issues are cited, so the body never makes a false claim.
    """
    keep, dropped = [], []
    for number in numbers:
        state, reason = states.get(number, (None, None))
        if state == "closed" and reason == "completed":
            keep.append(number)
        elif state is None:
            dropped.append((number, "not in the audit issue list"))
        else:
            dropped.append((number, f"state {state}, state_reason {reason or 'none'}"))
    return keep, dropped


def build_body(candidate, kind, env, related):
    lines = ["## Problem", "", candidate["problem"], "", "## Proposed fix", "", candidate["fix"], ""]
    lines += ["## Acceptance criteria", ""]
    lines += [f"- [ ] {item}" for item in candidate["acceptance"]]
    lines += ["", "## Locations", ""]
    lines += [f"- `{location}`" for location in candidate["locations"]]
    if related:
        lines.append("")
        lines += [
            f"#{number} was closed as fixed, but the problem remains."
            for number in related
        ]
    lines += [
        "",
        "---",
        f"Found by the periodic audit ({kind}, scope {env['AUDIT_RANGE']}, focus {env['AUDIT_FOCUS']}, "
        f"{candidate['principle']}, severity {candidate['severity']}). "
        f"Checked statically by {env['AUDIT_MODEL']}; not verified by building or running. "
        f"Line numbers refer to {env['AUDIT_REF']} {env['AUDIT_SHA']}.",
    ]
    return "\n".join(lines) + "\n"


def create_issue(title, body):
    with tempfile.NamedTemporaryFile(
        "w", suffix=".md", delete=False, encoding="utf-8"
    ) as f:
        f.write(body)
        body_file = f.name
    try:
        proc = subprocess.run(
            [
                "gh",
                "issue",
                "create",
                "--label",
                "audit",
                "--title",
                title,
                "--body-file",
                body_file,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        os.unlink(body_file)
    url = proc.stdout.strip().splitlines()
    return url[-1] if url else "(unknown URL)"


def existing_issues(repo):
    """Return existing audit issues as `title -> number` and `number -> (state, state_reason)`.

    Pull requests are excluded. Exit without filing if the list cannot be fetched.
    """
    try:
        proc = subprocess.run(
            [
                "gh",
                "api",
                "--paginate",
                f"repos/{repo}/issues?labels=audit&state=all&per_page=100",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as e:
        fail(f"cannot fetch existing audit issues: {e}")
    decoder = json.JSONDecoder()
    text = proc.stdout
    index = 0
    titles = {}
    states = {}
    # `gh api --paginate` prints one JSON array per page, back to back.
    while True:
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text):
            break
        try:
            page, index = decoder.raw_decode(text, index)
        except json.JSONDecodeError as e:
            fail(f"cannot parse the existing issue JSON: {e}")
        if not isinstance(page, list):
            fail("the existing issue JSON must be an array")
        for item in page:
            if not isinstance(item, dict) or "pull_request" in item:
                continue
            title, number = item.get("title"), item.get("number")
            if isinstance(title, str) and isinstance(number, int):
                titles.setdefault(title, number)
                states.setdefault(
                    number, (item.get("state"), item.get("state_reason"))
                )
    return titles, states


def write_summary(filed, skipped, excluded):
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    lines = ["## Filing results", ""]
    lines += [f"- Filed ({kind}): {url} — {title}" for kind, title, url in filed]
    lines += [f"- Skipped ({kind}): {title} — {reason}" for kind, title, reason in skipped]
    lines += [
        f"- Dropped from related_closed: #{number} ({reason}) — {title}"
        for title, number, reason in excluded
    ]
    with open(summary, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def file_issues(directory):
    env = {
        key: os.environ.get(key, "")
        for key in (
            "GH_REPO",
            "GH_TOKEN",
            "AUDIT_RANGE",
            "AUDIT_FOCUS",
            "AUDIT_REF",
            "AUDIT_SHA",
            "AUDIT_MODEL",
        )
    }
    missing = [key for key, value in env.items() if not value]
    if missing:
        fail(f"missing environment variables: {', '.join(missing)}")

    filed = []
    skipped = []
    excluded = []
    try:
        existing, existing_states = existing_issues(env["GH_REPO"])
        # Locations of filed candidates (one entry each), per kind.
        filed_locations = {kind: [] for kind in KINDS}
        for kind in KINDS:
            path = os.path.join(directory, f"candidates-{kind}.json")
            if not os.path.exists(path):
                continue
            kind_env = dict(env)
            model_path = os.path.join(directory, f"model-{kind}.txt")
            if os.path.exists(model_path):
                with open(model_path, encoding="utf-8") as f:
                    model = f.read().strip()
                if not re.fullmatch(r"[A-Za-z0-9._/:-]{1,100}", model):
                    fail(f"{model_path}: invalid model name: {model!r}")
                kind_env["AUDIT_MODEL"] = model
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, list):
                fail(f"{path} is not an array of candidates")
            count = 0
            for item in raw:
                try:
                    candidate = validate_candidate(item)
                except SystemExit as e:
                    skipped.append((kind, "(unknown title)", str(e)))
                    continue
                number = existing.get(candidate["title"])
                if number is not None:
                    # Treat an existing issue as filed: count it and remember its locations,
                    # so a rerun keeps the cap and deduplication intact.
                    count += 1
                    filed_locations[kind].extend(candidate["locations"])
                    ref = number if isinstance(number, str) else f"#{number}"
                    skipped.append(
                        (kind, candidate["title"], f"an issue with the same title already exists ({ref})")
                    )
                    continue
                # No deduplication within a kind; compare only against filed candidates of other kinds.
                filed_elsewhere = [
                    other
                    for other_kind, locations in filed_locations.items()
                    if other_kind != kind
                    for other in locations
                ]
                duplicate = next(
                    (
                        other
                        for other in filed_elsewhere
                        if any(overlaps(a, other) for a in candidate["locations"])
                    ),
                    None,
                )
                if duplicate is not None:
                    skipped.append(
                        (
                            kind,
                            candidate["title"],
                            f"same location as a filed candidate of another kind ({duplicate})",
                        )
                    )
                    continue
                if count >= MAX_ISSUES_PER_KIND:
                    skipped.append(
                        (
                            kind,
                            candidate["title"],
                            f"cap of {MAX_ISSUES_PER_KIND} issues per kind",
                        )
                    )
                    continue
                count += 1
                related, dropped = split_related_closed(
                    candidate["related_closed"], existing_states
                )
                excluded.extend(
                    (candidate["title"], number, reason) for number, reason in dropped
                )
                url = create_issue(
                    candidate["title"], build_body(candidate, kind, kind_env, related)
                )
                print(f"filed: {url} — {candidate['title']}")
                filed.append((kind, candidate["title"], url))
                filed_locations[kind].extend(candidate["locations"])
                # Update the lookup so the same title is not filed twice in one run.
                existing[candidate["title"]] = url
    finally:
        for kind, title, reason in skipped:
            print(f"skipped ({kind}): {title} — {reason}")
        print(f"filed {len(filed)}, skipped {len(skipped)}")
        for title, number, reason in excluded:
            print(f"dropped from related_closed: #{number} ({reason}) — {title}")
        write_summary(filed, skipped, excluded)


USAGE = "usage: issues.py extract <report.md> <out.json> | issues.py file <dir>"


def main(argv):
    if len(argv) == 4 and argv[1] == "extract":
        extract(argv[2], argv[3])
        return 0
    if len(argv) == 3 and argv[1] == "file":
        file_issues(argv[2])
        return 0
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
