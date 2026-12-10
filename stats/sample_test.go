// Copyright 2015 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package stats

import (
	"math"
	"testing"
)

func TestSampleQuantile(t *testing.T) {
	s := Sample{Xs: []float64{15, 20, 35, 40, 50}}
	testFunc(t, "Quantile", s.Quantile, map[float64]float64{
		-1:  15,
		0:   15,
		.05: 15,
		.30: 19.666666666666666,
		.40: 27,
		.95: 50,
		1:   50,
		2:   50,
	})
}

func TestMeanCI(t *testing.T) {
	var xs []float64
	naneq := func(a, b float64) bool {
		return a == b || (math.IsNaN(a) && math.IsNaN(b))
	}
	check := func(conf, wmean, wlo, whi float64) {
		t.Helper()
		mean, lo, hi := MeanCI(xs, conf)
		if !(naneq(mean, wmean) && naneq(lo, wlo) && naneq(hi, whi)) {
			t.Errorf("for %v, want %v@[%v,%v], got %v@[%v,%v]", xs, wmean, wlo, whi, mean, lo, hi)
		}
	}

	xs = []float64{-8, 2, 3, 4, 5, 6}
	check(0, 2, 2, 2)
	check(0.95, 2, -3.351092806089359, 7.351092806089359)
	check(0.99, 2, -6.39357495385287, 10.39357495385287)
	check(1, 2, -inf, inf)

	xs = []float64{1}
	check(0, 1, 1, 1)
	check(0.95, 1, -inf, inf)
	check(1, 1, -inf, inf)

	xs = nil
	check(0, math.NaN(), math.NaN(), math.NaN())
	check(0.95, math.NaN(), math.NaN(), math.NaN())
	check(1, math.NaN(), math.NaN(), math.NaN())
}

// nanInfEq compares floats treating NaN as equal to NaN and
// distinguishing the infinities.
func nanInfEq(a, b float64) bool {
	if math.IsNaN(a) || math.IsNaN(b) {
		return math.IsNaN(a) && math.IsNaN(b)
	}
	return a == b
}

// abserrEq compares floats with an absolute tolerance of 1e-8, while
// still treating NaN as equal to NaN and preserving infinities.
func abserrEq(a, b float64) bool {
	if math.IsNaN(a) || math.IsNaN(b) {
		return math.IsNaN(a) && math.IsNaN(b)
	}
	if math.IsInf(a, 0) || math.IsInf(b, 0) {
		return a == b
	}
	return math.Abs(a-b) <= 1e-8
}

func TestWeightedMeanCI(t *testing.T) {
	xs := []float64{-8, 2, 3, 4, 5, 6}
	ws := []float64{0.5, 1.5, 2, 0.5, 1, 1.5}

	// Reference values for the reliability-weighted t interval:
	// n_eff = 4.9, dof = 3.9, s² = 56/3.9 (t quantiles from a
	// high-precision reference).
	check := func(conf, wmean, wlo, whi float64) {
		t.Helper()
		s := Sample{Xs: xs, Weights: ws}
		mean, lo, hi := s.MeanCI(conf)
		for _, got := range [][2]float64{{wmean, mean}, {wlo, lo}, {whi, hi}} {
			if !abserrEq(got[0], got[1]) {
				t.Errorf("conf=%v: want mean CI %v@[%v,%v], got %v@[%v,%v]",
					conf, wmean, wlo, whi, mean, lo, hi)
				break
			}
		}
		// The reported mean must match Sample.Mean.
		if !abserrEq(mean, s.Mean()) {
			t.Errorf("conf=%v: MeanCI mean %v != Mean %v", conf, mean, s.Mean())
		}
	}
	check(0, 3, 3, 3)
	check(0.9, 3, -0.6764372675956736, 6.676437267595674)
	check(0.95, 3, -1.801285361287599, 7.801285361287599)
	check(0.99, 3, -5.0212015423891145, 11.021201542389115)
	check(1, 3, math.Inf(-1), math.Inf(1))

	// Scaling all weights must leave the statistics unchanged, even
	// for extreme scales.
	for _, mul := range []float64{3, 1e-6, 12345.6789, 1e-300, 1e200} {
		ws2 := make([]float64, len(ws))
		for i := range ws {
			ws2[i] = ws[i] * mul
		}
		mean, lo, hi := Sample{Xs: xs, Weights: ws2}.MeanCI(0.95)
		if !abserrEq(3, mean) || !abserrEq(-1.801285361287599, lo) ||
			!abserrEq(7.801285361287599, hi) {
			t.Errorf("scale %v: got %v@[%v,%v], want 3@[-1.801...,7.801...]", mul, mean, lo, hi)
		}
	}

	// Permuting the observations must leave the statistics unchanged.
	perm := []int{3, 0, 5, 1, 4, 2}
	xsp := make([]float64, len(xs))
	wsp := make([]float64, len(ws))
	for i, j := range perm {
		xsp[i], wsp[i] = xs[j], ws[j]
	}
	mean, lo, hi := Sample{Xs: xsp, Weights: wsp}.MeanCI(0.95)
	if !abserrEq(3, mean) || !abserrEq(-1.801285361287599, lo) ||
		!abserrEq(7.801285361287599, hi) {
		t.Errorf("permuted: got %v@[%v,%v]", mean, lo, hi)
	}

	// Uniform (but non-unit) weights must reproduce the unweighted
	// interval exactly, including its confidence conventions.
	uniform := make([]float64, len(xs))
	for i := range uniform {
		uniform[i] = 2.5
	}
	for _, conf := range []float64{0, 0.95, 0.99, 1} {
		um, ulo, uhi := MeanCI(xs, conf)
		wm, wlo, whi := Sample{Xs: xs, Weights: uniform}.MeanCI(conf)
		if um != wm || ulo != wlo || uhi != whi {
			t.Errorf("conf=%v: uniform weights %v@[%v,%v] != unweighted %v@[%v,%v]",
				conf, wm, wlo, whi, um, ulo, uhi)
		}
	}

	// Insufficient information must not produce a fabricated finite
	// interval: a single effective observation gives infinite bounds.
	single := Sample{Xs: []float64{1, 2, 3}, Weights: []float64{0, 4, 0}}
	mean, lo, hi = single.MeanCI(0.95)
	if !nanInfEq(2, mean) || !nanInfEq(math.Inf(-1), lo) || !nanInfEq(math.Inf(1), hi) {
		t.Errorf("single weighted obs: got %v@[%v,%v], want 2@[-inf,+inf]", mean, lo, hi)
	}
	// At confidence 0 the width is still 0.
	mean, lo, hi = single.MeanCI(0)
	if !nanInfEq(2, mean) || !nanInfEq(2, lo) || !nanInfEq(2, hi) {
		t.Errorf("single weighted obs, conf 0: got %v@[%v,%v], want 2@[2,2]", mean, lo, hi)
	}

	// No positive weight: even the mean is undefined.
	noweight := Sample{Xs: []float64{1, 2}, Weights: []float64{0, 0}}
	mean, lo, hi = noweight.MeanCI(0.95)
	if !(math.IsNaN(mean) && math.IsNaN(lo) && math.IsNaN(hi)) {
		t.Errorf("zero weights: got %v@[%v,%v], want NaN@[NaN,NaN]", mean, lo, hi)
	}

	// A single observation is too small for a finite interval.
	one := Sample{Xs: []float64{1}, Weights: []float64{1}}
	mean, lo, hi = one.MeanCI(0.95)
	if !nanInfEq(1, mean) || !nanInfEq(math.Inf(-1), lo) || !nanInfEq(math.Inf(1), hi) {
		t.Errorf("one obs: got %v@[%v,%v], want 1@[-inf,+inf]", mean, lo, hi)
	}

	// Zero-weight observations are simply ignored.
	twoeff := Sample{Xs: []float64{1, 2, 3}, Weights: []float64{1, 0, 1}}
	mean, lo, hi = twoeff.MeanCI(0.95)
	if !abserrEq(2, mean) || !abserrEq(-10.706204736174694, lo) ||
		!abserrEq(14.706204736174694, hi) {
		t.Errorf("two effective obs: got %v@[%v,%v]", mean, lo, hi)
	}

	// Constant data with sufficient weight has a zero-width interval.
	constant := Sample{Xs: []float64{3, 3, 3}, Weights: []float64{1, 2, 3}}
	mean, lo, hi = constant.MeanCI(0.95)
	if mean != 3 || lo != 3 || hi != 3 {
		t.Errorf("constant data: got %v@[%v,%v], want 3@[3,3]", mean, lo, hi)
	}
}

func TestWeightedVariance(t *testing.T) {
	xs := []float64{-8, 2, 3, 4, 5, 6}
	ws := []float64{0.5, 1.5, 2, 0.5, 1, 1.5}

	// Unbiased reliability-weighted variance: 56/3.9.
	s := Sample{Xs: xs, Weights: ws}
	if !abserrEq(14.35897435897436, s.Variance()) {
		t.Errorf("weighted variance: got %v, want 14.35897435897436", s.Variance())
	}
	if !abserrEq(3.7893237337253676, s.StdDev()) {
		t.Errorf("weighted stddev: got %v, want 3.7893237337253676", s.StdDev())
	}

	// Scale and permutation invariance.
	scaled := make([]float64, len(ws))
	for i := range ws {
		scaled[i] = ws[i] * 7
	}
	if !abserrEq(s.Variance(), Sample{Xs: xs, Weights: scaled}.Variance()) {
		t.Error("variance changed when weights were rescaled")
	}
	perm := []int{3, 0, 5, 1, 4, 2}
	xsp := make([]float64, len(xs))
	wsp := make([]float64, len(ws))
	for i, j := range perm {
		xsp[i], wsp[i] = xs[j], ws[j]
	}
	if !abserrEq(s.Variance(), Sample{Xs: xsp, Weights: wsp}.Variance()) {
		t.Error("variance changed when observations were permuted")
	}

	// Uniform weights reproduce the unweighted sample variance exactly.
	uniform := make([]float64, len(xs))
	for i := range uniform {
		uniform[i] = 2.5
	}
	us := Sample{Xs: xs, Weights: uniform}
	if Variance(xs) != us.Variance() {
		t.Error("uniform-weight variance != unweighted variance")
	}

	// Variance is undefined when the precision cannot be estimated.
	for _, c := range []struct {
		xs, ws []float64
	}{
		{[]float64{1, 2, 3}, []float64{0, 4, 0}},
		{[]float64{1, 2}, []float64{0, 0}},
	} {
		s := Sample{Xs: c.xs, Weights: c.ws}
		if !math.IsNaN(s.Variance()) || !math.IsNaN(s.StdDev()) {
			t.Errorf("insufficient sample %+v: variance %v, stddev %v, want NaN", c, s.Variance(), s.StdDev())
		}
	}
}
