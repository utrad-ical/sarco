"""bin/orientation.py, in-plane part (v8.6.1): a volume whose x / y axes point the other way in its header (x-y-,
x-y+, x+y-) is turned to x+y+ physically (voxels reversed, header turned, every voxel keeps its physical position);
restore puts the labels back into the frame of the input; swap / oblique headers are left as they are."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

O = str(Path(__file__).resolve().parents[1] / "bin" / "orientation.py")
CASES = {"id": ((1, 0, 0, 0, 1, 0, 0, 0, 1), False, False, "x+y+"),
         "rot": ((-1, 0, 0, 0, -1, 0, 0, 0, 1), True, True, "x-y-"),
         "mirx": ((-1, 0, 0, 0, 1, 0, 0, 0, -1), True, False, "x-y+"),
         "miry": ((1, 0, 0, 0, -1, 0, 0, 0, 1), False, True, "x+y-"),
         "swap": ((0, 1, 0, 1, 0, 0, 0, 0, 1), False, False, "swap")}


def vol(tmp, direction, name, seed=0):
    a = np.random.default_rng(seed).integers(-1000, 1000, (6, 7, 8)).astype(np.int16)
    im = sitk.GetImageFromArray(a)
    im.SetDirection(direction); im.SetSpacing((0.7, 0.8, 2.5)); im.SetOrigin((10, 20, 30))
    p = tmp / f"{name}.nii.gz"
    sitk.WriteImage(im, str(p))
    return a, sitk.ReadImage(str(p)), p


def run(*a):
    r = subprocess.run([sys.executable, O, *map(str, a)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def check(tmp, n, p, *extra):
    out, rep = tmp / f"{n}_out.nii.gz", tmp / n / "__orientation.json"
    run("check", "--input", p, "--output", out, "--report", rep, "--model", tmp / "none.pt", "--device", "cpu", *extra)
    return sitk.ReadImage(str(out)), rep


@pytest.mark.parametrize("n", list(CASES))
def test_turn_and_restore(tmp_path, n):
    d, fx, fy, pat = CASES[n]
    a, im, p = vol(tmp_path, d, n)
    o, rp = check(tmp_path, n, p)
    rep = json.loads(rp.read_text())
    assert (rep["flip_x"], rep["flip_y"], rep["inplane"]) == (fx, fy, pat)
    exp = a[:, ::-1] if fy else a
    exp = exp[:, :, ::-1] if fx else exp
    assert np.array_equal(sitk.GetArrayFromImage(o), exp)
    assert np.allclose(o.GetSpacing(), im.GetSpacing())
    if n == "swap":
        assert np.allclose(o.GetDirection(), im.GetDirection(), atol=1e-4)
        assert np.allclose(o.GetOrigin(), im.GetOrigin(), atol=1e-3)
    else:
        dd = np.array(o.GetDirection()).reshape(3, 3)
        assert dd[0, 0] > 0 and dd[1, 1] > 0                            # turned header: x+y+
        for z, y, x in [(0, 0, 0), (2, 1, 3), (5, 6, 7)]:               # same physical position
            yc = a.shape[1] - 1 - y if fy else y
            xc = a.shape[2] - 1 - x if fx else x
            assert np.allclose(o.TransformIndexToPhysicalPoint((xc, yc, z)),
                               im.TransformIndexToPhysicalPoint((x, y, z)), atol=1e-3)
    # labels made in the canonical frame go back to the input frame, also with the slices reversed
    lab_in = (a > 0).astype(np.uint8)
    for zflip in (False, True):
        rep["flipped"] = zflip
        rp.write_text(json.dumps(rep))
        canon = lab_in[::-1] if zflip else lab_in
        canon = canon[:, ::-1] if fy else canon
        canon = canon[:, :, ::-1] if fx else canon
        L = sitk.GetImageFromArray(np.ascontiguousarray(canon)); L.CopyInformation(o)
        for k in ("result", "visceral"):
            sitk.WriteImage(L, str(rp.parent / f"x_L3.{k}.nii.gz"))
        run("restore", "--report", rp, "--resultdir", rp.parent)
        for k in ("result", "visceral"):
            r = sitk.ReadImage(str(rp.parent / f"x_L3.{k}.nii.gz"))
            assert np.array_equal(sitk.GetArrayFromImage(r), lab_in), (zflip, k)
            assert np.allclose(r.GetDirection(), im.GetDirection(), atol=1e-4)
            assert np.allclose(r.GetOrigin(), im.GetOrigin(), atol=1e-3)


def test_no_inplane_keeps_v860_behaviour(tmp_path):
    a, _, p = vol(tmp_path, CASES["rot"][0], "rot")
    o, _ = check(tmp_path, "rot", p, "--no-inplane")
    assert np.array_equal(sitk.GetArrayFromImage(o), a)


def test_v860_report_still_restores(tmp_path):
    a, _, _ = vol(tmp_path, CASES["id"][0], "v")
    d = tmp_path / "old"; d.mkdir()
    (d / "__orientation.json").write_text(json.dumps({"input": "x", "output": "y", "n_slices": 6, "flipped": True}))
    sitk.WriteImage(sitk.GetImageFromArray((a[::-1] > 0).astype(np.uint8)), str(d / "x_L1.result.nii.gz"))
    run("restore", "--report", d / "__orientation.json", "--resultdir", d)
    assert np.array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(d / "x_L1.result.nii.gz"))), (a > 0).astype(np.uint8))
