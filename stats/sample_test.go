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

func TestSampleQuantileWeighted(t *testing.T) {
	// Equal weights: the weighted quantile must interpolate
	// continuously instead of jumping to an observation, so the
	// median of 0, 10, 20, 30 is 15.
	eq := Sample{Xs: []float64{0, 10, 20, 30}, Weights: []float64{1, 1, 1, 1}}
	testFunc(t, "weighted Quantile", eq.Quantile, map[float64]float64{
		-1:  0,
		0:   0,
		.25: 5,
		.5:  15,
		.75: 25,
		1:   30,
		2:   30,
	})

	// Unequal weights {1, 2, 3, 4}, total weight 10.  Knots (in q)
	// are 0.05, 0.2, 0.45 and 0.8; interpolation is linear in
	// cumulative-weight space.
	w := Sample{Xs: []float64{0, 10, 20, 30}, Weights: []float64{1, 2, 3, 4}}
	testFunc(t, "weighted Quantile", w.Quantile, map[float64]float64{
		0:   0,
		.05: 0,
		.2:  10,
		.25: 12,
		.35: 16,
		.45: 20,
		.5:  21.428571428571427,
		.75: 28.571428571428573,
		.8:  30,
		1:   30,
	})

	// Interpolation error must be well below one part in 10^10.
	// q = 0.35 lands exactly halfway between the knots at q = 0.2
	// (x = 10) and q = 0.45 (x = 20), so the result must be 16
	// within floating point rounding.
	if got, want := w.Quantile(0.35), 16.0; math.Abs(got-want) > 1e-12 {
		t.Errorf("Quantile(0.35) = %v, want %v", got, want)
	}
}

func TestSampleQuantileWeightedOrdering(t *testing.T) {
	xs := []float64{0, 10, 20, 30}
	ws := []float64{1, 2, 3, 4}

	sorted := Sample{Xs: append([]float64(nil), xs...), Weights: append([]float64(nil), ws...), Sorted: true}
	// Same observations in a different input permutation.
	perm := Sample{Xs: []float64{20, 0, 30, 10}, Weights: []float64{3, 1, 4, 2}}

	for k := 0; k <= 100; k++ {
		q := float64(k) / 100
		got, want := perm.Quantile(q), sorted.Quantile(q)
		if got != want {
			t.Errorf("Quantile(%v) = %v on permuted input, want %v", q, got, want)
		}
	}

	// Explicitly sorting a copy must produce the same quantile curve.
	sortedPerm := perm.Copy().Sort()
	for k := 0; k <= 100; k++ {
		q := float64(k) / 100
		if got, want := sortedPerm.Quantile(q), sorted.Quantile(q); got != want {
			t.Errorf("sorted Quantile(%v) = %v, want %v", q, got, want)
		}
	}
}

func TestSampleQuantileWeightedConvention(t *testing.T) {
	// The original unweighted R8 convention must be preserved: the
	// unweighted sample keeps its R8 values.
	xs := []float64{15, 20, 35, 40, 50}
	unweighted := Sample{Xs: append([]float64(nil), xs...)}
	testFunc(t, "unweighted Quantile", unweighted.Quantile, map[float64]float64{
		.30: 19.666666666666666,
		.40: 27,
		.95: 50,
	})

	// A weighted sample with unit weights must follow the weighted
	// midpoint convention (median exactly between the middle values).
	unit := Sample{Xs: append([]float64(nil), xs...), Weights: []float64{1, 1, 1, 1, 1}}
	testFunc(t, "unit-weighted Quantile", unit.Quantile, map[float64]float64{
		.1: 15,
		.3: 20,
		.5: 35,
		.7: 40,
		.9: 50,
	})

	// Scaling every weight by a common factor, even to the millions,
	// must not change the quantile curve.
	base := Sample{Xs: []float64{0, 10, 20, 30}, Weights: []float64{1, 2, 3, 4}}
	big := Sample{Xs: []float64{0, 10, 20, 30}, Weights: []float64{250000, 500000, 750000, 1000000}}
	for k := 0; k <= 100; k++ {
		q := float64(k) / 100
		if got, want := big.Quantile(q), base.Quantile(q); math.Abs(got-want) > 1e-10 {
			t.Errorf("Quantile(%v) = %v after scaling weights to millions, want %v", q, got, want)
		}
	}
}

func TestSampleQuantileWeightedEdgeCases(t *testing.T) {
	// All-zero weights have no defined quantile.
	zero := Sample{Xs: []float64{0, 10, 20, 30}, Weights: []float64{0, 0, 0, 0}}
	if got := zero.Quantile(0.5); !math.IsNaN(got) {
		t.Errorf("all-zero-weight Quantile = %v, want NaN", got)
	}

	// Empty sample.
	if got := (Sample{}).Quantile(0.5); !math.IsNaN(got) {
		t.Errorf("empty Quantile = %v, want NaN", got)
	}

	// Zero weights mixed in between positive ones are ignored, so the
	// effective sample is the four equal-weight observations 0..30.
	mixed := Sample{
		Xs:      []float64{-99, 0, -99, 10, -99, 20, -99, 30, -99},
		Weights: []float64{0, 1, 0, 1, 0, 1, 0, 1, 0},
	}
	testFunc(t, "mixed-weight Quantile", mixed.Quantile, map[float64]float64{
		0:   0,
		.5:  15,
		.75: 25,
		1:   30,
	})

	// A single positive-weight observation is always returned.
	single := Sample{Xs: []float64{42, 7}, Weights: []float64{0, 3}}
	for _, q := range []float64{0, 0.25, 0.5, 0.75, 1} {
		if got := single.Quantile(q); got != 7 {
			t.Errorf("single-weight Quantile(%v) = %v, want 7", q, got)
		}
	}
}

func TestSampleQuantileWeightedNoExpansion(t *testing.T) {
	// Total weight in the millions must not cause storage
	// proportional to the weight: quantile lookup on an already
	// sorted weighted sample must allocate nothing.
	s := Sample{
		Xs:      []float64{0, 10, 20, 30},
		Weights: []float64{250000, 250000, 250000, 250000},
		Sorted:  true,
	}
	if allocs := testing.AllocsPerRun(100, func() {
		if got := s.Quantile(0.5); math.Abs(got-15) > 1e-10 {
			t.Fatalf("Quantile(0.5) = %v, want 15", got)
		}
	}); allocs != 0 {
		t.Errorf("sorted weighted Quantile allocated %v times per run, want 0", allocs)
	}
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
