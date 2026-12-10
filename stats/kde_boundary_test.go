// Copyright 2015 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package stats

import (
	"math"
	"testing"
)

// integrateKDE integrates the KDE PDF from a to b with the midpoint rule.
func integrateKDE(k KDE, a, b float64, n int) float64 {
	h := (b - a) / float64(n)
	sum := 0.0
	for i := 0; i < n; i++ {
		sum += k.PDF(a + (float64(i)+0.5)*h)
	}
	return sum * h
}

// checkKDEBoundaryConsistency verifies that the density integrates to one
// over the support, that every interval's density integral matches the
// CDF increment, that the CDF is monotone, and that its endpoints are 0
// and 1.
func checkKDEBoundaryConsistency(t *testing.T, k KDE, lo, hi float64) {
	t.Helper()

	if got := integrateKDE(k, lo, hi, 2000); math.Abs(got-1) > 1e-5 {
		t.Errorf("%+v: density integrates to %g over support, want 1", k, got)
	}
	for _, iv := range [][2]float64{
		{lo, (lo + hi) / 2},
		{(lo + hi) / 2, hi},
		{lo + 0.1*(hi-lo), lo + 0.9*(hi-lo)},
		{lo + 0.2*(hi-lo), lo + 0.7*(hi-lo)},
	} {
		integ := integrateKDE(k, iv[0], iv[1], 2000)
		inc := k.CDF(iv[1]) - k.CDF(iv[0])
		if math.Abs(integ-inc) > 1e-5 {
			t.Errorf("%+v: density integral over [%g, %g] is %g, CDF increment is %g",
				k, iv[0], iv[1], integ, inc)
		}
	}

	if got := k.CDF(lo); got != 0 {
		t.Errorf("%+v: CDF(%g)=%g, want 0", k, lo, got)
	}
	if got := k.CDF(hi); got != 1 {
		t.Errorf("%+v: CDF(%g)=%g, want 1", k, hi, got)
	}
	prev := 0.0
	for i := 0; i <= 1000; i++ {
		x := lo + (hi-lo)*float64(i)/1000
		if i == 1000 {
			x = math.Nextafter(hi, lo)
		}
		v := k.CDF(x)
		if v < prev {
			t.Errorf("%+v: CDF is not monotone at %g: %g after %g", k, x, v, prev)
			break
		}
		if v > 1 {
			t.Errorf("%+v: CDF(%g)=%g exceeds 1", k, x, v)
			break
		}
		prev = v
	}
}

func TestKDEFiniteSupportReflection(t *testing.T) {
	for _, kernel := range []KDEKernel{EpanechnikovKernel, GaussianKernel} {
		for _, bandwidth := range []float64{0.2, 1, 3, 10} {
			// A bandwidth wider than the support makes many reflected
			// images overlap, which is where the reflection math matters.
			k := KDE{
				Sample:      Sample{Xs: []float64{0.3}},
				Kernel:      kernel,
				Bandwidth:   bandwidth,
				BoundaryMin: 0,
				BoundaryMax: 1,
			}
			checkKDEBoundaryConsistency(t, k, 0, 1)
		}
	}

	// Weighted sample with observations spread across the support.
	k := KDE{
		Sample:      Sample{Xs: []float64{0.1, 0.4, 0.9}, Weights: []float64{1, 2, 3}},
		Kernel:      GaussianKernel,
		Bandwidth:   2,
		BoundaryMin: 0,
		BoundaryMax: 1,
	}
	checkKDEBoundaryConsistency(t, k, 0, 1)
}

func TestKDEReflectMirrored(t *testing.T) {
	xs := []float64{0.15, 0.55, 0.85}
	weights := []float64{1, 2, 3}
	for _, kernel := range []KDEKernel{EpanechnikovKernel, GaussianKernel} {
		for _, bandwidth := range []float64{0.2, 1, 3} {
			k := KDE{
				Sample:      Sample{Xs: xs, Weights: weights},
				Kernel:      kernel,
				Bandwidth:   bandwidth,
				BoundaryMin: 0,
				BoundaryMax: 1,
			}
			mirroredXs := make([]float64, len(xs))
			for i, x := range xs {
				mirroredXs[i] = -x
			}
			mk := KDE{
				Sample:      Sample{Xs: mirroredXs, Weights: weights},
				Kernel:      kernel,
				Bandwidth:   bandwidth,
				BoundaryMin: -1,
				BoundaryMax: 0,
			}
			for i := 1; i < 100; i++ {
				x := float64(i) / 100
				if got, want := mk.PDF(-x), k.PDF(x); math.Abs(got-want) > 1e-9 {
					t.Errorf("%+v: mirrored PDF(-%g)=%g, want %g", k, x, got, want)
					break
				}
				if got, want := mk.CDF(-x), 1-k.CDF(x); math.Abs(got-want) > 1e-9 {
					t.Errorf("%+v: mirrored CDF(-%g)=%g, want %g", k, x, got, want)
					break
				}
			}
		}
	}
}

func TestKDEReflectHalfInfinite(t *testing.T) {
	baseSample := Sample{Xs: []float64{0.3, 1.2}}
	for _, kernel := range []KDEKernel{EpanechnikovKernel, GaussianKernel} {
		for _, bandwidth := range []float64{0.2, 1, 5} {
			base := KDE{Sample: baseSample, Kernel: kernel, Bandwidth: bandwidth}

			// Support [0, inf): reflection at 0 keeps its original meaning.
			k := KDE{
				Sample:      baseSample,
				Kernel:      kernel,
				Bandwidth:   bandwidth,
				BoundaryMin: 0,
				BoundaryMax: math.Inf(1),
			}
			for _, x := range []float64{0.1, 0.3, 0.7, 2} {
				if got, want := k.PDF(x), base.PDF(x)+base.PDF(-x); math.Abs(got-want) > 1e-9 {
					t.Errorf("%+v: PDF(%g)=%g, want %g", k, x, got, want)
					break
				}
				if got, want := k.CDF(x), base.CDF(x)-base.CDF(-x); math.Abs(got-want) > 1e-9 {
					t.Errorf("%+v: CDF(%g)=%g, want %g", k, x, got, want)
					break
				}
			}

			// Support (-inf, 1]: reflection at 1 keeps its original meaning.
			k = KDE{
				Sample:      baseSample,
				Kernel:      kernel,
				Bandwidth:   bandwidth,
				BoundaryMin: math.Inf(-1),
				BoundaryMax: 1,
			}
			for _, x := range []float64{-1, 0, 0.3, 0.7} {
				if got, want := k.PDF(x), base.PDF(x)+base.PDF(2-x); math.Abs(got-want) > 1e-9 {
					t.Errorf("%+v: PDF(%g)=%g, want %g", k, x, got, want)
					break
				}
				if got, want := k.CDF(x), base.CDF(x)+1-base.CDF(2-x); math.Abs(got-want) > 1e-9 {
					t.Errorf("%+v: CDF(%g)=%g, want %g", k, x, got, want)
					break
				}
			}
		}
	}
}

func TestKDEFiniteSupportWideBandwidth(t *testing.T) {
	for _, kernel := range []KDEKernel{EpanechnikovKernel, GaussianKernel} {
		// The bandwidth is three orders of magnitude wider than the
		// support; the density should be essentially uniform and the
		// query must terminate promptly.
		k := KDE{
			Sample:      Sample{Xs: []float64{0.3}},
			Kernel:      kernel,
			Bandwidth:   1000,
			BoundaryMin: 0,
			BoundaryMax: 1,
		}
		for _, x := range []float64{0.1, 0.5, 0.9} {
			if got := k.PDF(x); math.IsNaN(got) || math.IsInf(got, 0) || math.Abs(got-1) > 1e-4 {
				t.Errorf("%+v: PDF(%g)=%g, want approximately 1", k, x, got)
			}
			if got := k.CDF(x); math.IsNaN(got) || got < 0 || got > 1 {
				t.Errorf("%+v: CDF(%g)=%g, want a value in [0, 1]", k, x, got)
			}
		}
	}
}
