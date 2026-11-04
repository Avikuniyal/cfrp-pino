import numpy as np
from cfrp_pino.signal.taps import contact_time, make_pulse
import pytest

fs = 192000


def test_contact_time_accuracy():
    np.random.seed(0)
    taus = [0.15e-3, 1.08e-3]
    for tau_val in taus:
        errors = []
        for i in range(20):
            onset = 0.001 + np.random.uniform(0, 1 / fs)
            t, force = make_pulse(tau_val, fs, 0.004, onset, peak = -1 if(i%2!=0) else 1.0)
            forceCopy = force.copy()
            errors.append((contact_time(force, fs)-tau_val)/tau_val)
            assert np.array_equal(force, forceCopy), "Force Array Changed"
        print("tau =", tau_val, "biggest error =", np.max(np.abs(errors)) * 100, "%")
        assert np.max(np.abs(errors)) * 100 < 0.5, "Some errors larger than 0.5%"


# Known Pulse for Remaining Tests
def known_pulse():
    np.random.seed(1)
    onset = 0.001 + np.random.uniform(0, 1/fs)
    t, force = make_pulse(0.3e-3, fs, 0.004, onset)
    onset_index = int(onset * fs)
    return force, onset_index


# Test 2: Check that contact time still works with a constant offset added to the signal
def test_contact_time_offset():
    force, _ = known_pulse()
    err = np.abs(contact_time(force + 0.3, fs) - 0.3e-3) / 0.3e-3
    print("Error =", err * 100, "%")
    assert err * 100 < 0.5, "Offset broke the contact time calculation"


# Test 3: Check that valueAlert for peak landing in quiet region works
def test_contact_time_peak_in_quiet():
    force, onset_index = known_pulse()
    start = onset_index + 20
    with pytest.raises(ValueError, match="too late"):
        contact_time(force[start:], fs)


# Test 4: Check that valueAlert for signal running off the edge of the window works
def test_contact_time_off_edge():
    force, onset_index = known_pulse()
    end = onset_index + 40
    with pytest.raises(ValueError, match="off the edge"):
        contact_time(force[:end], fs)

        
    
