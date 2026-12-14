#!/usr/bin/env python
"""Validate experiments/receipt.json against the files it describes.

  python scripts/validate_receipt.py experiments/receipt.json            # consistency
  python scripts/validate_receipt.py experiments/receipt.json --strict   # + every profile's gate must be "act"
  python scripts/validate_receipt.py experiments/receipt.json --profile smoke   # one section only

Checks, for every profile in the receipt:
  * the schema fields are present and typed;
  * the lockfile, config, inputs and every artifact still have the recorded SHA-256 (npz: content hash);
  * each claim status equals the status in the checker report the claim cites (re-read from disk);
  * the gate outcome is the one the rules in scripts/make_receipt.py give for those statuses;
  * the compute block equals the profile's record in experiments/compute.json;
  * the replay block matches replay_report.json and the trace file's hash.
Exit code 0 if valid, 1 otherwise. Any edit to a result file after the receipt was written is detected.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mmas.pipeline import sha256_content, sha256_file   # noqa: E402

PROFILE_KEYS = {"profile": str, "config": str, "config_sha256": str, "compute": dict, "inputs": dict,
                "claims": list, "artifacts": dict, "gate": dict}
CLAIM_KEYS = ("claim_id", "text", "obligation", "checker", "status", "gated")
OUTCOMES = ("act", "request_evidence", "refuse")


def expected_outcome(sec):
    by_id = {c["claim_id"]: c["status"] for c in sec["claims"]}
    gated = sec["gate"]["gated_claims"]
    no_ev = bool(sec.get("evidence_missing"))
    bad = ((not sec["compute"].get("all_steps_ok") and not no_ev)
           or (sec.get("replay") is not None and not sec["replay"]["passed"])
           or any(by_id.get(c) == "fail" for c in gated))
    if bad:
        return "refuse"
    if no_ev or any(by_id.get(c, "no_data") == "no_data" for c in gated):
        return "request_evidence"
    return "act"


def check_hash(errors, path_rel, recorded, what):
    p = os.path.join(ROOT, path_rel)
    if not os.path.exists(p):
        errors.append(f"{what} missing: {path_rel}")
    elif sha256_content(p) != recorded:
        errors.append(f"{what} changed since the receipt was written: {path_rel}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("receipt")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--profile", help="validate only this profile's section (used by run_config.py after a run)")
    a = ap.parse_args()
    rec = json.load(open(a.receipt))
    errors, notes = [], []

    for k in ("schema", "repository", "environment", "profiles"):
        if k not in rec:
            errors.append(f"receipt lacks '{k}'")
    if errors:
        return finish(errors, notes)
    env = rec["environment"]
    if env.get("lockfile_sha256"):
        check_hash(errors, env["lockfile"], env["lockfile_sha256"], "lockfile")
    else:
        errors.append("no lockfile hash recorded")
    comp_path = os.path.join(ROOT, "experiments", "compute.json")
    compute = json.load(open(comp_path))["profiles"] if os.path.exists(comp_path) else {}
    if not rec["profiles"]:
        errors.append("receipt has no profile")

    if a.profile and a.profile not in rec["profiles"]:
        errors.append(f"receipt has no profile '{a.profile}'")
    for name, sec in rec["profiles"].items():
        if a.profile and name != a.profile:
            continue
        tag = f"[{name}]"
        for k, t in PROFILE_KEYS.items():
            if not isinstance(sec.get(k), t):
                errors.append(f"{tag} field '{k}' missing or not {t.__name__}")
        if any(not isinstance(sec.get(k), PROFILE_KEYS[k]) for k in PROFILE_KEYS):
            continue
        check_hash(errors, sec["config"], sec["config_sha256"], f"{tag} config")
        for path, h in sec["inputs"].items():
            check_hash(errors, path, h, f"{tag} input")
        for path, h in sec["artifacts"].items():
            check_hash(errors, path, h, f"{tag} artifact")
        if not sec["artifacts"] and not sec.get("evidence_missing"):
            errors.append(f"{tag} no artifacts recorded")

        # claims against the report they cite
        reports = {}
        for c in sec["claims"]:
            if any(k not in c for k in CLAIM_KEYS):
                errors.append(f"{tag} claim lacks one of {CLAIM_KEYS}: {c.get('claim_id')}")
                continue
            path, _, field = c["checker"].partition("#status.")
            if path not in reports:
                full = os.path.join(ROOT, path)
                reports[path] = json.load(open(full)) if os.path.exists(full) else None
            rep = reports[path]
            if rep is None:
                if c["status"] != "no_data":
                    errors.append(f"{tag} checker report missing: {path}")
                continue
            st = rep["status"].get(field, "absent")
            want = "absent" if st == "absent" else ("no_data" if st is None else ("pass" if st else "fail"))
            if want != c["status"]:
                errors.append(f"{tag} claim {c['claim_id']}: receipt says {c['status']}, report says {want}")
        for g in sec["gate"].get("gated_claims", []):
            if g not in {c["claim_id"] for c in sec["claims"]}:
                errors.append(f"{tag} gated claim {g} has no claim entry")

        # compute block equals compute.json
        rec_c = compute.get(name)
        if rec_c is None:
            errors.append(f"{tag} no record in experiments/compute.json")
        else:
            bad_steps = [s for s in rec_c.get("steps", []) if s["exit_code"] != 0]
            ev = len(bad_steps) == 1 and bad_steps[0]["step"] == "fetch" and bad_steps[0]["exit_code"] == 3
            if bool(sec.get("evidence_missing")) != ev:
                errors.append(f"{tag} evidence_missing flag disagrees with the step exit codes in compute.json")
            for k, v in sec["compute"].items():
                if rec_c.get(k) != v:
                    errors.append(f"{tag} compute.{k} = {v!r} in receipt but {rec_c.get(k)!r} in compute.json")

        # replay
        rp = sec.get("replay")
        if rp is not None:
            check_hash(errors, rp["trace"], rp["trace_sha256"], f"{tag} trace")
            rr_path = os.path.join(ROOT, os.path.dirname(rp["trace"]), "replay_report.json")
            rr = json.load(open(rr_path)) if os.path.exists(rr_path) else None
            if rr is None:
                errors.append(f"{tag} replay_report.json missing")
            elif bool(rr["passed"]) != rp["passed"] or rr["checked"] != rp["checked"]:
                errors.append(f"{tag} replay block differs from replay_report.json")

        # gate
        out = sec["gate"].get("outcome")
        if out not in OUTCOMES:
            errors.append(f"{tag} gate outcome {out!r} not in {OUTCOMES}")
        elif out != expected_outcome(sec):
            errors.append(f"{tag} gate says {out} but the recorded statuses give {expected_outcome(sec)}")
        notes.append(f"{tag} gate = {out}; claims: " + ", ".join(
            f"{c['claim_id']}={c['status']}{'*' if c['gated'] else ''}" for c in sec["claims"]) + "  (* gated)")
        if a.strict and out != "act":
            errors.append(f"{tag} strict: gate outcome is {out}, not act")
    return finish(errors, notes)


def finish(errors, notes):
    for n in notes:
        print(n)
    for e in errors:
        print("INVALID", e)
    print("RECEIPT " + ("VALID" if not errors else f"INVALID ({len(errors)} problem(s))"))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
