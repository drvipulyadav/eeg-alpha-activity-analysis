import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy import signal
from analysis import (FS, CHANNELS, EDFRecording, windows, clean_mask, psd_for_windows,
                      bandpower, power_for_recording, summarize, read_edf)

def create_edf(path, labels, signals):
    # Small synthetic EDF+C fixture with different scale per channel, one data block per second.
    seconds=60
    def field(x,n): return str(x).encode("ascii").ljust(n,b" ")
    n=len(labels)
    h=b"".join([field(0,8),field("synthetic",80),field("synthetic",80),
                field("01.01.00",8),field("00.00.00",8),field(256*(n+1),8),
                field("EDF+C",44),field(seconds,8),field(1,8),field(n,4)])
    for values,size in ((labels,16),([""]*n,80),(["uV"]*n,8),([-100]*n,8),
                        ([100]*n,8),([-1000]*n,8),([1000]*n,8),([""]*n,80),
                        ([160]*n,8),([""]*n,32)):
        h+=b"".join(field(x,size) for x in values)
    interleaved=np.stack([np.asarray(x,dtype="<i2").reshape(seconds,160) for x in signals],axis=1)
    path.write_bytes(h+interleaved.tobytes())

class TestEEG(unittest.TestCase):
    def test_calibration_and_reordered_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"synth.edf"
            vals=np.arange(60*160)%100
            create_edf(p,["O2..","Oz.","O1."],[vals,vals*2,vals*3])
            rec=read_edf(p)
            self.assertEqual(rec.seconds,60)
            self.assertEqual(rec.fs,FS)
            np.testing.assert_allclose(rec.signals_uv["O1"],vals*.3)
            np.testing.assert_allclose(rec.signals_uv["O2"],vals*.1)

    def test_truncated_edf(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"synth.edf"
            vals=np.zeros(60*160)
            create_edf(p,list(CHANNELS),[vals]*3)
            p.write_bytes(p.read_bytes()[:-2])
            with self.assertRaises(ValueError): read_edf(p)

    def test_missing_channel(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"synth.edf"
            vals=np.zeros(60*160)
            create_edf(p,["O1","O2","Cz"],[vals]*3)
            with self.assertRaises(ValueError): read_edf(p)

    def test_welch_equivalence_and_known_power(self):
        t=np.arange(60*FS)/FS
        x=10*np.sin(2*np.pi*10*t)+3*np.sin(2*np.pi*20*t)+51
        w=windows(x,FS)
        self.assertEqual(w.shape,(24,640))
        f,p=psd_for_windows(w,FS)
        fw,pw=signal.welch(x[5*FS:55*FS],fs=FS,window="hann",nperseg=640,noverlap=320,
                           detrend="constant",scaling="density")
        np.testing.assert_allclose(f,fw)
        np.testing.assert_allclose(p,pw,rtol=1e-10,atol=1e-12)
        self.assertAlmostEqual(bandpower(f,p,(8,13)),50.,places=7)
        self.assertAlmostEqual(bandpower(f,p,(1,40)),54.5,places=7)

    def test_artifact_rule(self):
        w=np.array([[0.,0.,0.],[0.,1.,0.],[0.,200.,0.],[0.,201.,0.],[0.,float("nan"),0.]])
        np.testing.assert_array_equal(clean_mask(w),[False,True,True,False,False])

    def test_known_ratio(self):
        t=np.arange(60*FS)/FS
        eo=10*np.sin(2*np.pi*10*t)
        ec=20*np.sin(2*np.pi*10*t)
        a,_=power_for_recording(EDFRecording(FS,60,{ch:eo for ch in CHANNELS}),True)
        b,_=power_for_recording(EDFRecording(FS,60,{ch:ec for ch in CHANNELS}),True)
        s=summarize([(a,b),(a,b)])
        self.assertAlmostEqual(s["geometric_mean_power_ratio_ec_over_eo"],4.)
        self.assertAlmostEqual(s["mean_paired_db_ec_over_eo"],10*np.log10(4))
        self.assertEqual(s["pairs_ec_greater_than_eo"],2)

    def test_insufficient_clean_windows(self):
        x=np.zeros(60*FS)
        rec=EDFRecording(FS,60,{ch:x for ch in CHANNELS})
        result,counts=power_for_recording(rec,True)
        self.assertIsNone(result)
        self.assertEqual(counts,[0,0,0])

    def test_small_sample_summary(self):
        self.assertEqual(summarize([])["included_pairs"],0)

if __name__ == "__main__": unittest.main()
