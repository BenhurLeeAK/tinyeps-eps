#!/usr/bin/env python3
"""
hil_runner.py - hardware-in-the-loop test: stream simulated EPS telemetry to the detector over
a serial port (the STM32 Nucleo-F446RE) or to the host build of the same protocol, and compare
every verdict with the Python reference.

  # 1) no hardware needed (tests the runner + protocol against the C code on your PC):
  make all && python3 hil/hil_runner.py --host-sim build/te_host_sim

  # 2) real board (ST-Link virtual COM port; Linux /dev/ttyACM0, Windows COM5, macOS /dev/cu.usbmodem*):
  python3 hil/hil_runner.py --port /dev/ttyACM0 --baud 115200 --sweep exp

Writes results/hil_<label>.json  (label = 'host-sim' or 'stm32').
"""
import argparse, json, os, queue, subprocess, struct, sys, threading, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from eps_sim import generate_run                      # noqa: E402
from export_c import reference_stream                 # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "results")


class Link:
    """Binary frames out, ASCII lines in (reader thread so the MCU never blocks on us)."""
    def __init__(self, port=None, baud=115200, host_sim=None):
        self.q = queue.Queue()
        if host_sim:
            self.p = subprocess.Popen([host_sim], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
            self._w, self._r = self.p.stdin, self.p.stdout
            self.label = "host-sim"
        else:
            import serial                                 # pip install pyserial
            self.ser = serial.Serial(port, baud, timeout=0.05)
            self._w = self.ser
            self._r = self.ser
            self.label = "stm32"
            time.sleep(1.5)                               # board resets when the port opens
            self.ser.reset_input_buffer()
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        buf = b""
        while True:
            try:
                ch = self._r.read(1) if not hasattr(self, "ser") else self.ser.read(256)
            except Exception:
                return
            if not ch:
                if hasattr(self, "p") and self.p.poll() is not None:
                    return
                continue
            buf += ch
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self.q.put(line.decode(errors="replace").strip())

    @staticmethod
    def frame(cmd, payload=b""):
        c = cmd if isinstance(cmd, int) else ord(cmd)
        return bytes([0xA5, c]) + payload + bytes([(c + sum(payload)) & 0xFF])

    def send(self, cmd, payload=b""):
        self._w.write(self.frame(cmd, payload))
        if hasattr(self._w, "flush"):
            self._w.flush()

    def sample(self, v, i):
        self.send("D", struct.pack("<10H", *[int(x) for x in v], *[int(x) for x in i]))

    def drain(self, wait=0.0):
        out = []
        end = time.time() + wait
        while True:
            try:
                out.append(self.q.get(timeout=max(0.0, end - time.time()) if wait else 0.0))
            except queue.Empty:
                break
        return out

    def request(self, cmd, payload=b"", prefix=("OK", "I,", "T,"), timeout=3.0):
        self.send(cmd, payload)
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            if line.startswith(prefix):
                return line
        raise TimeoutError(f"no reply to command {cmd!r}")

    def close(self):
        try:
            if hasattr(self, "p"):
                self.p.stdin.close(); self.p.wait(timeout=2)
            else:
                self.ser.close()
        except Exception:
            pass


def parse_w(line):
    f = line.split(",")
    return dict(n=int(f[1]), decided=int(f[2]), positive=int(f[3]), alarm=int(f[4]),
                score=int(f[5]) / 1000.0, panel=int(f[6]), kind=int(f[7]),
                maxV=int(f[8]), maxI=int(f[9]), cycles=int(f[10]))


def stream(link, V, I, settle=0.3, pace=0.0):
    """Send all samples, collect W lines (and M lines). Returns (windows, model_events)."""
    wins, ev = [], []
    for k in range(len(V)):
        link.sample(V[k], I[k])
        if pace:
            time.sleep(pace)
        if k % 25 == 0:
            for ln in link.drain():
                (wins if ln.startswith("W,") else ev).append(parse_w(ln) if ln.startswith("W,") else ln)
    for ln in link.drain(settle):
        (wins if ln.startswith("W,") else ev).append(parse_w(ln) if ln.startswith("W,") else ln)
    return wins, ev


def compare(wins, ref):
    n = min(len(wins), len(ref))
    bad = 0
    for a, r in zip(wins[:n], ref[:n]):
        ok = (a["decided"] == r["decided"] and a["positive"] == r["positive"] and a["alarm"] == r["alarm"])
        if r["decided"]:
            ok &= (a["panel"] == r["panel"] and a["kind"] == r["kind"] and abs(a["score"] - r["score"]) < 0.01)
        bad += (not ok)
    return dict(windows_expected=len(ref), windows_received=len(wins), mismatches=bad)


def agreement_test(link, w, b, seeds):
    rows, cyc = [], []
    for sd in seeds:
        run = generate_run(sd)
        link.request("R")
        wins, _ = stream(link, run["V"], run["I"])
        ref = reference_stream(run, w, b)
        c = compare(wins, ref)
        c.update(seed=sd, fault_type=run["fault_type"])
        rows.append(c); cyc += [x["cycles"] for x in wins]
    tot_w = sum(r["windows_expected"] for r in rows); tot_bad = sum(r["mismatches"] for r in rows) + \
        sum(abs(r["windows_expected"] - r["windows_received"]) for r in rows)
    return dict(runs=rows, total_windows=tot_w, total_mismatches=tot_bad,
                window_cycles_mean=float(np.mean(cyc)) if cyc else None,
                window_cycles_max=int(max(cyc)) if cyc else None)


def bitflip_sweep(link, w, b, mode="exp", seg=1200, flip_at=400):
    """Flip single bits of the LIVE model on the MCU mid-stream, protection ON vs OFF."""
    for sd in range(7000, 7200):
        run = generate_run(sd, fault_type=1)
        if run["onset"] + seg < len(run["V"]):
            break
    V = run["V"][run["onset"]:run["onset"] + seg]; I = run["I"][run["onset"]:run["onset"] + seg]
    seg_run = dict(V=V, I=I, fault=np.ones(seg, bool))
    ref = reference_stream(seg_run, w, b)
    after = [r for r in ref if r["n"] > flip_at and r["decided"]]
    bits = [(wd, bt) for wd in range(7) for bt in (range(32) if mode == "all" else range(23, 32))]
    out = {}
    for protect in (1, 0):
        harmful = 0
        for wd, bt in bits:
            link.request("R"); link.request("P", bytes([protect]))
            wins = []
            for k in range(seg):
                link.sample(V[k], I[k])
                if k == flip_at:
                    link.drain(0.05)
                    link.request("X", bytes([wd * 32 + bt]))
                if k % 25 == 0:
                    wins += [parse_w(l) for l in link.drain() if l.startswith("W,")]
            wins += [parse_w(l) for l in link.drain(0.3) if l.startswith("W,")]
            got = {x["n"]: x for x in wins}
            wrong = sum(1 for r in after if r["n"] not in got or got[r["n"]]["positive"] != r["positive"])
            harmful += (wrong / max(len(after), 1)) > 0.2
        out["protection_on" if protect else "protection_off"] = dict(
            flips_tested=len(bits), flips_causing_wrong_verdicts=harmful)
    link.request("P", bytes([1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port"); ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--host-sim"); ap.add_argument("--runs", type=int, default=6)
    ap.add_argument("--sweep", choices=["none", "exp", "all"], default="exp")
    a = ap.parse_args()
    if not (a.port or a.host_sim):
        ap.error("give --port or --host-sim")
    m = json.load(open(os.path.join(RES, "model.json")))
    w = np.array(m["w"], np.float32).astype(np.float64); b = float(np.float32(m["b"]))
    link = Link(a.port, a.baud, a.host_sim)
    info = link.request("I"); print("device:", info)
    rep = dict(label=link.label, device_info=info)
    rep["agreement"] = agreement_test(link, w, b, seeds=range(9000, 9000 + a.runs))
    print("agreement:", {k: v for k, v in rep["agreement"].items() if k != "runs"})
    t = link.request("T"); rep["timing_T"] = t; print("timing:", t)
    if a.sweep != "none":
        rep["bitflip_sweep"] = bitflip_sweep(link, w, b, a.sweep); print("bit-flip sweep:", rep["bitflip_sweep"])
    link.close()
    path = os.path.join(RES, f"hil_{link.label}.json")
    json.dump(rep, open(path, "w"), indent=2); print("wrote", path)


if __name__ == "__main__":
    main()
