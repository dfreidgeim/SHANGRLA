import math
import numpy as np
import scipy as sp
import sys
import pytest

from shangrla.core.NonnegMean import NonnegMean

##########################################################################################
class TestNonnegMean:

    def test_alpha_mart(self):
        eps = 0.0001  # Generic small value

        # When all the items are 1/2, estimated p for a mean of 1/2 should be 1.
        s = np.ones(5)/2
        test = NonnegMean(N=int(10**6))
        np.testing.assert_almost_equal(test.alpha_mart(s)[0],1.0)
        test.t = eps
        np.testing.assert_array_less(test.alpha_mart(s)[1][1:],[eps]*(len(s)-1))

        s = [0.6,0.8,1.0,1.2,1.4]
        test.u=2
        np.testing.assert_array_less(test.alpha_mart(s)[1][1:],[eps]*(len(s)-1))

        s1 = [1, 0, 1, 1, 0, 0, 1]
        test.u=1
        test.N = 7
        test.t = 3/7
        alpha_mart1 = test.alpha_mart(s1)[1]
        # p-values should be big until the last, which should be 0
        print(f'{alpha_mart1=}')
        assert(not any(np.isnan(alpha_mart1)))
        assert(alpha_mart1[-1] == 0)

        s2 = [1, 0, 1, 1, 0, 0, 0]
        alpha_mart2 = test.alpha_mart(s2)[1]
        # Since s1 and s2 only differ in the last observation,
        # the resulting martingales should be identical up to the next-to-last.
        # Final entry in alpha_mart2 should be 1
        assert(all(np.equal(alpha_mart2[0:(len(alpha_mart2)-1)],
                            alpha_mart1[0:(len(alpha_mart1)-1)])))
        print(f'{alpha_mart2=}')

    def test_shrink_trunc(self):
        epsj = lambda c, d, j: c/math.sqrt(d+j-1)
        Sj = lambda x, j: 0 if j==1 else np.sum(x[0:j-1])
        tj = lambda N, t, x, j: (N*t - Sj(x, j))/(N-j+1) if np.isfinite(N) else t
        etas = [.51, .55, .6]  # alternative means
        t = 1/2
        u = 1
        d = 10
        f = 0
        vrand =  sp.stats.bernoulli.rvs(1/2, size=20)
        v = [
            np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
            np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0]),
            vrand
        ]
        test_inf = NonnegMean(N=np.inf, t=t, u=u, d=d, f=f)
        test_fin = NonnegMean(          t=t, u=u, d=d, f=f)
        for eta in etas:
            c = (eta-t)/2
            test_inf.c = c
            test_inf.eta = eta
            test_fin.c=c
            test_fin.eta=eta
            for x in v:
                N = len(x)
                test_fin.N = N
                xinf = test_inf.shrink_trunc(x)
                xfin = test_fin.shrink_trunc(x)
                yinf = np.zeros(N)
                yfin = np.zeros(N)
                for j in range(1,N+1):
                    est = (d*eta + Sj(x,j))/(d+j-1)
                    most = u*(1-np.finfo(float).eps)-epsj(c,d,j)
                    yinf[j-1] = np.minimum(np.maximum(t+epsj(c,d,j), est), most)
                    yfin[j-1] = np.minimum(np.maximum(tj(N,t,x,j)+epsj(c,d,j), est), most)
                np.testing.assert_allclose(xinf, yinf)
                np.testing.assert_allclose(xfin, yfin)

    def test_kaplan_markov(self):
        s = np.ones(5)
        test = NonnegMean(u=1, N=np.inf, t=1/2)
        np.testing.assert_almost_equal(test.kaplan_markov(s)[0], 2**-5)
        s = np.array([1, 1, 1, 1, 1, 0])
        test.g=0.1
        np.testing.assert_almost_equal(test.kaplan_markov(s)[0],(1.1/.6)**-5)
        test.random_order = False
        np.testing.assert_almost_equal(test.kaplan_markov(s)[0],(1.1/.6)**-5 * .6/.1)
        s = np.array([1, -1])
        try:
            test.kaplan_markov(s)
        except ValueError:
            pass
        else:
            raise AssertionError

    def test_kaplan_wald(self):
        s = np.ones(5)
        test = NonnegMean()
        np.testing.assert_almost_equal(test.kaplan_wald(s)[0], 2**-5)
        s = np.array([1, 1, 1, 1, 1, 0])
        test.g = 0.1
        np.testing.assert_almost_equal(test.kaplan_wald(s)[0], (1.9)**-5)
        test.random_order = False
        np.testing.assert_almost_equal(test.kaplan_wald(s)[0], (1.9)**-5 * 10)
        s = np.array([1, -1])
        try:
            test.kaplan_wald(s)
        except ValueError:
            pass
        else:
            raise AssertionError

    def test_sample_size(self):
        eta = 0.75
        u = 1
        N = 1000
        t = 1/2
        alpha = 0.05
        prefix = True
        quantile = 0.5
        reps=None
        prefix=False

        test = NonnegMean(test=NonnegMean.alpha_mart,
                              estim=NonnegMean.fixed_alternative_mean,
                              u=u, N=N, t=t, eta=eta)

        x = np.ones(math.floor(N/200))
        sam_size = test.sample_size(x=x, alpha=alpha, reps=reps, prefix=prefix, quantile=quantile)
        np.testing.assert_equal(sam_size, 8) # ((.75/.5)*1+(.25/.5)*0)**8 = 25 > 1/alpha, so sam_size=8
    #
        reps=100
        sam_size = test.sample_size(x=x, alpha=alpha, reps=reps, prefix=prefix, quantile=quantile)
        np.testing.assert_equal(sam_size, 8) # all simulations should give the same answer
    #
        x = 0.75*np.ones(math.floor(N/200))
        sam_size = test.sample_size(x=x, alpha=alpha, reps=reps, prefix=prefix, quantile=quantile)
        np.testing.assert_equal(sam_size, 14) # ((.75/.5)*.75+(.25/.5)*.25)**14 = 22.7 > 1/alpha, so sam_size=14
    #
        g = 0.1
        x = np.ones(math.floor(N/200))

        test = NonnegMean(test=NonnegMean.kaplan_wald,
                              estim=NonnegMean.fixed_alternative_mean,
                              u=u, N=N, t=t, eta=eta, g=g)
        sam_size = test.sample_size(x=x, alpha=alpha, reps=None, prefix=prefix, quantile=quantile)
    #   p-value is \prod ((1-g)*x/t + g), so
        kw_size = math.ceil(math.log(1/alpha)/math.log((1-g)/t + g))
        np.testing.assert_equal(sam_size, kw_size)

        x = 0.75*np.ones(math.floor(N/200))
        sam_size = test.sample_size(x=x, alpha=alpha, reps=None, prefix=prefix, quantile=quantile)
    #   p-value is \prod ((1-g)*x/t + g), so
        kw_size = math.ceil(math.log(1/alpha)/math.log(0.75*(1-g)/t + g))
        np.testing.assert_equal(sam_size, kw_size)

    def test_lam_to_eta_to_lam(self):
        N = 100
        u = 1
        test = NonnegMean(N=N, u=u)
        for lam in [0.5, 1, 2]:
            for mu in [0.5, 0.7, 0.9]:
                eta = mu*(1+lam*(u-mu))
                np.testing.assert_almost_equal(test.lam_to_eta(lam, mu), eta)
                np.testing.assert_almost_equal(test.eta_to_lam(test.lam_to_eta(lam, mu), mu), lam)
        lam = np.array([0.5, 0.6, 0.7])
        mu = np.array([0.6, 0.65, 0.55])
        eta = np.array(list(mu[i]*(1+lam[i]*(u-mu[i])) for i in range(len(lam))))
        np.testing.assert_almost_equal(test.lam_to_eta(lam, mu), eta)
        np.testing.assert_almost_equal(test.eta_to_lam(test.lam_to_eta(lam, mu), mu), lam)

    def test_agrapa(self):
        t = 0.5
        c_g_0 = 0.5
        c_g_m = 0.99
        c_g_g = 0
        N = np.inf
        u = 1
        n=10
        # test for sampling with replacement, constant c
        for val in [0.6, 0.7]:
            for lam in [0.2, 0.5]:
                test = NonnegMean(N=N, u=u, bet=NonnegMean.fixed_bet,
                                  c_grapa_0=c_g_0, c_grapa_m=c_g_m, c_grapa_grow=c_g_g,
                                  lam=lam)
                x = val*np.ones(n)
                lam_0 = test.agrapa(x)
                term = max(0, min(c_g_0/t, (val-t)/(val-t)**2))
                lam_t = term*np.ones_like(x)
                lam_t[0] = lam
                np.testing.assert_almost_equal(lam_0, lam_t)
        # test for sampling without replacement, growing c, but zero sample variance
        N = 10
        n = 5
        t = 0.5
        c_g_0 = 0.6
        c_g_m = 0.9
        c_g_g = 2
        for val in [0.75, 0.9]:
            for lam in [0.25, 0.5]:
                test = NonnegMean(N=N, u=u, bet=NonnegMean.agrapa,
                                  c_grapa_0=c_g_0, c_grapa_max=c_g_m, c_grapa_grow=c_g_g,
                                  lam=lam)
                x = val*np.ones(n)
                lam_0 = test.agrapa(x)
                t_adj = np.array([(N*t - i*val)/(N-i) for i in range(n)])
                mj = val
                lam_t = (mj-t_adj)/(mj-t_adj)**2
                lam_t = np.insert(lam_t, 0, lam)[0:-1]
                j = np.arange(n)
                cj = c_g_0 + (c_g_m-c_g_0)*(1-1/(1+c_g_g*np.sqrt(j)))
                lam_t = np.minimum(cj/t_adj, lam_t)
                np.testing.assert_almost_equal(lam_0, lam_t)

    def test_betting_mart(self):
        N = np.inf
        n = 20
        t = 0.5
        u = 1
        for val in [0.75, 0.9]:
            for lam in [0.25, 0.5]:
                test = NonnegMean(N=N, u=u, bet=NonnegMean.fixed_bet, lam=lam)
                x = val*np.ones(n)
                np.testing.assert_almost_equal(test.betting_mart(x)[0], 1/(1+lam*(val-t))**n)

    def test_mix_betting_mart(self):
        N = np.inf
        n = 20
        t = 0.5
        u = 1
        lams = np.linspace(0,1/t,100)
        for val in [0.55, 0.7, 0.9]:
                test = NonnegMean(N=N, u=u, t=t)
                x = val*np.ones(n)
                assert len(test.mix_betting_mart(x=x, lam=lams)[1]) == len(x)
                assert test.mix_betting_mart(x=x, lam=lams)[0] < 0.5 # check that the P-value is always small by the end


    def test_kelly_optimal(self):
        N = np.inf
        n = 20
        t = 0.5
        u = 1
        test = NonnegMean(N=N, u=u, bet=NonnegMean.kelly_optimal)
        x = np.append(np.ones(int(n/2)), 0.1 * np.ones(int(n/2)))
        assert np.all(0 < test.kelly_optimal(x)) and np.all(test.kelly_optimal(x) < 1/t)
        x = np.append(np.ones(int(n/2)), np.ones(int(n/2)))
        assert  np.all(test.kelly_optimal(x) == 1/t)
        x = 0.3 * np.ones(n)
        assert np.all(test.kelly_optimal(x) == 0)
        test = NonnegMean(N=N, u=u, bet=NonnegMean.kelly_optimal, pop=x)
        assert np.all(test.kelly_optimal(np.ones(3)) == 0)


    def test_sjm(self):
        # test_sjm_with_replacement:
        test = NonnegMean()
        S, Stot, j, m = test.sjm(np.inf, 0.52, np.array([1, 0, 0.5, 4, 0.5]))
        np.testing.assert_array_equal(S, np.array([0, 1, 1, 1.5, 5.5]))
        assert Stot == 6
        np.testing.assert_array_equal(j, np.array([1, 2, 3, 4, 5]))
        np.testing.assert_array_equal(m, np.array([0.52, 0.52, 0.52, 0.52, 0.52]))

        # test_sjm_without_replacement:
        test = NonnegMean()
        S, Stot, j, m = test.sjm(5, 1.53, np.array([1, 2, 0.5, 1, 4]))
        np.testing.assert_array_equal(S, np.array([0, 1, 3, 3.5, 4.5]))
        assert Stot == 8.5
        np.testing.assert_array_equal(j, np.array([1, 2, 3, 4, 5]))
        np.testing.assert_array_almost_equal(m, np.array([1.53, 1.6625, 1.55, 2.075, 3.15]))

        # test_sjm_with_sample_larger_than_population:
        test = NonnegMean()
        with pytest.raises(AssertionError):
            test.sjm(4, 0.55, np.array([1, 2, 3, 4, 5]))

        # test_sjm_with_non_integer_population:
        test = NonnegMean()
        with pytest.raises(AssertionError):
            test.sjm(4.5, 0.56, np.array([1, 2, 3, 4, 5]))


    def test_trunc_mix_beta(self):  # NEW
        """Test TruncMix Beta across WR ternary, WoR ternary, and general [0, u] paths."""
        from scipy import integrate  # NEW

        def _exact_beta_bets(x, N, u, t, a1, a2):  # NEW
            """Independent quadrature oracle for TruncMix(Beta) bets."""
            x = np.asarray(x, dtype=float)  # NEW
            scaled_t = t / u  # NEW
            scaled_x = x / u  # NEW
            n = len(x)  # NEW
            expected = np.zeros(n)  # NEW
            scaled_m = [  # NEW
                ((N * t - np.sum(x[:j])) / (N - j)) / u if np.isfinite(N) else scaled_t  # NEW
                for j in range(n)  # NEW
            ]  # NEW
            for j in range(n):  # NEW
                t_adj = scaled_m[j]  # NEW
                if t_adj <= 0.0 or t_adj >= 1.0:  # NEW
                    break  # NEW

                def unnorm_post(b, stop=j):  # NEW
                    val = (b ** (a1 - 1.0)) * ((1.0 - b) ** (a2 - 1.0))  # NEW
                    for i in range(stop):  # NEW
                        mi = scaled_m[i]  # NEW
                        xi = scaled_x[i]  # NEW
                        val *= mi * (1.0 - xi) + (xi - mi) * b  # NEW
                    return val  # NEW

                denom, _ = integrate.quad(unnorm_post, scaled_t, 1.0, epsabs=1e-12, epsrel=1e-10)  # NEW
                numer, _ = integrate.quad(lambda b: b * unnorm_post(b), scaled_t, 1.0, epsabs=1e-12, epsrel=1e-10)  # NEW
                eta_j = numer / denom  # NEW
                lam_j = (eta_j - t_adj) / (t_adj * (1.0 - t_adj)) if eta_j > t_adj else 0.0  # NEW
                expected[j] = lam_j / u  # NEW
            return expected  # NEW

        # 1. WR ternary: exact multi-step oracle and cross-check against general path  # NEW
        x_wr = np.array([1.0, 0.0, 1.0, 0.5, 1.0, 0.5])  # NEW
        for prior in [(1.0, 1.0), (0.1, 17.9)]:  # NEW
            est_fast = NonnegMean(t=0.5, u=1.0, N=np.inf, prior=prior)  # NEW
            est_gen = NonnegMean(t=0.5, u=1.0, N=np.inf, prior=prior, force_general=True)  # NEW
            bets_fast = est_fast.trunc_mix_beta(x_wr)  # NEW
            bets_gen = est_gen.trunc_mix_beta(x_wr)  # NEW
            expected = _exact_beta_bets(x_wr, np.inf, 1.0, 0.5, *prior)  # NEW
            np.testing.assert_allclose(bets_fast, expected, rtol=1e-7, atol=1e-9)  # NEW
            np.testing.assert_allclose(bets_gen, expected, rtol=1e-7, atol=1e-9)  # NEW

        # 2. WoR ternary: exercises t_adj > 0.5 (phi), t_adj < 0.5 (zeta), and t_adj == 0.5  # NEW
        x_wor = np.array([0.0, 0.5, 1.0, 1.0, 0.5, 0.0, 0.5])  # NEW
        for N_wor in [20, 5000, 50000]:  # NEW
            for prior in [(1.0, 1.0), (0.1, 17.9)]:  # NEW
                est_fast = NonnegMean(t=0.5, u=1.0, N=N_wor, prior=prior)  # NEW
                bets_fast = est_fast.trunc_mix_beta(x_wor)  # NEW
                expected = _exact_beta_bets(x_wor, N_wor, 1.0, 0.5, *prior)  # NEW
                np.testing.assert_allclose(bets_fast, expected, rtol=1e-7, atol=1e-9)  # NEW
                if N_wor == 20:  # cross-check WoR ternary against general path  # NEW
                    est_gen = NonnegMean(t=0.5, u=1.0, N=N_wor, prior=prior, force_general=True)  # NEW
                    np.testing.assert_allclose(est_gen.trunc_mix_beta(x_wor), expected, rtol=1e-7, atol=1e-9)  # NEW

        # 3. General [0, u]: exact oracle across WR/WoR, u != 1, x[0] == t, and use_window=False cases  # NEW
        general_cases = [  # NEW
            (np.inf, 2.0, 0.5, (0.1, 17.9), [0.5, 1.4, 0.2, 1.8, 0.9, 0.0]),      # u != 1, x[0] == t, list input  # NEW
            (30, 1.5, 0.75, (1.0, 1.0), np.array([0.9, 0.3, 1.2, 0.75, 1.5, 0.6])),  # WoR continuous  # NEW
            (np.inf, 10.0, 1.0, (0.1, 17.9), np.array([1.0, 2.5, 0.0, 4.0, 1.5])),   # scaled_t=0.1 -> use_window=False  # NEW
            (np.inf, 1.0, 0.5, (0.5, 0.5), np.array([0.7, 0.2, 0.8, 0.4, 0.9])),     # a2 < 1 -> use_window=False  # NEW
        ]  # NEW
        for N_val, u_val, t_val, prior, x_val in general_cases:  # NEW
            est = NonnegMean(t=t_val, u=u_val, N=N_val, prior=prior)  # NEW
            bets = est.trunc_mix_beta(x_val)  # NEW
            expected = _exact_beta_bets(x_val, N_val, u_val, t_val, *prior)  # NEW
            np.testing.assert_allclose(bets, expected, rtol=1e-6, atol=1e-8)  # NEW

        # 4. Scale invariance in general [0, u] path and betting_mart equivalence  # NEW
        u_scale, t_scale = 3.5, 1.4  # NEW
        x_scale = np.array([1.5, 0.7, 2.8, 3.1, 0.0, 2.0, 1.4, 2.5])  # NEW
        test_u = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_beta, N=50, u=u_scale, t=t_scale)  # NEW
        test_1 = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_beta, N=50, u=1.0, t=t_scale / u_scale)  # NEW
        np.testing.assert_allclose(test_u.trunc_mix_beta(x_scale) * u_scale, test_1.trunc_mix_beta(x_scale / u_scale), rtol=1e-7, atol=1e-9)  # NEW
        p_u, hist_u = test_u.betting_mart(x_scale)  # NEW
        p_1, hist_1 = test_1.betting_mart(x_scale / u_scale)  # NEW
        np.testing.assert_allclose(p_u, p_1, rtol=1e-7)  # NEW
        np.testing.assert_allclose(hist_u, hist_1, rtol=1e-7)  # NEW

        # 5. Stress tests: WR ternary across 0%, 20%, 80%, 100% half-votes  # NEW
        rng = np.random.default_rng(42)  # NEW
        for p_half in [0.0, 0.2, 0.8, 1.0]:  # NEW
            p_rem = 1.0 - p_half  # NEW
            x_stress = rng.choice([0.0, 0.5, 1.0], size=200, p=[0.3 * p_rem, p_half, 0.7 * p_rem])  # NEW
            test = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_beta, N=np.inf, u=1.0, t=0.5)  # NEW
            bets = test.trunc_mix_beta(x_stress)  # NEW
            assert np.all(np.isfinite(bets))  # NEW
            assert np.all((bets >= 0.0) & (bets <= 2.0 + 1e-12))  # NEW
            p_val, p_hist = test.betting_mart(x_stress)  # NEW
            assert np.all(np.isfinite(p_hist))  # NEW
            if p_half == 1.0:  # NEW
                np.testing.assert_allclose(bets, bets[0])  # NEW
                np.testing.assert_almost_equal(p_val, 1.0)  # NEW
            elif p_half <= 0.2:  # NEW
                assert p_val < 0.05  # NEW

        # 6. Stress tests: WoR ternary with matrix_trunc_dim cap and boundary termination  # NEW
        x_trunc = rng.choice([0.0, 0.5, 1.0], size=40, p=[0.2, 0.5, 0.3])  # NEW
        est_cap = NonnegMean(t=0.5, u=1.0, N=100, matrix_trunc_dim=5)  # NEW
        bets_cap = est_cap.trunc_mix_beta(x_trunc)  # NEW
        _, _, _, m_cap = est_cap.sjm(100, 0.5, x_trunc)  # NEW
        assert np.all(np.isfinite(bets_cap))  # NEW
        assert np.all((bets_cap >= 0.0) & (bets_cap <= 1.0 / m_cap + 1e-12))  # NEW

        # Predictability: altering only final draw must leave all earlier bets identical  # NEW
        x_alt = x_trunc.copy()  # NEW
        x_alt[-1] = 1.0 if x_alt[-1] != 1.0 else 0.0  # NEW
        np.testing.assert_array_equal(bets_cap[:-1], est_cap.trunc_mix_beta(x_alt)[:-1])  # NEW

        # WoR boundary termination when t_adj <= 0 or t_adj >= 1  # NEW
        test_end = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_beta, N=6, u=1.0, t=0.5)  # NEW
        x_hi = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])  # NEW
        bets_hi = test_end.trunc_mix_beta(x_hi)  # NEW
        np.testing.assert_array_equal(bets_hi[3:], 0.0)  # NEW
        assert test_end.betting_mart(x_hi)[1][-1] == 0.0  # NEW

        x_lo = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])  # NEW
        bets_lo = test_end.trunc_mix_beta(x_lo)  # NEW
        np.testing.assert_array_equal(bets_lo[3:], 0.0)  # NEW
        np.testing.assert_almost_equal(test_end.betting_mart(x_lo)[0], 1.0)  # NEW

        # 7. Stress test: comparison-audit outlier spike in Path 3 (adaptive wall expansion)  # NEW
        x_spike = np.concatenate([np.full(30, 0.525), [0.0], np.full(10, 0.525)])  # NEW
        est_dps8 = NonnegMean(t=0.5, u=1.05, N=500, dps_accuracy=8)  # NEW
        est_dps12 = NonnegMean(t=0.5, u=1.05, N=500, dps_accuracy=12)  # NEW
        bets_dps8 = est_dps8.trunc_mix_beta(x_spike)  # NEW
        bets_dps12 = est_dps12.trunc_mix_beta(x_spike)  # NEW
        _, _, _, m_spike = est_dps8.sjm(500, 0.5, x_spike)  # NEW
        assert np.all(np.isfinite(bets_dps8))  # NEW
        assert np.all((bets_dps8 >= 0.0) & (bets_dps8 <= 1.0 / m_spike + 1e-12))  # NEW
        np.testing.assert_allclose(bets_dps8, bets_dps12, rtol=1e-6, atol=1e-8)  # NEW

        # 8. Input validation and edge cases  # NEW
        assert len(NonnegMean(N=10).trunc_mix_beta(np.array([]))) == 0  # NEW
        with pytest.raises(ValueError):  # NEW
            NonnegMean(prior=(0.0, 1.0)).trunc_mix_beta(np.array([1.0, 0.0]))  # NEW
        with pytest.raises(ValueError):  # NEW
            NonnegMean(prior=(1.0, -2.0)).trunc_mix_beta(np.array([1.0, 0.0]))  # NEW
        with pytest.raises(AssertionError):  # NEW
            NonnegMean(N=3).trunc_mix_beta(np.array([1.0, 0.0, 1.0, 0.0]))  # NEW
        with pytest.raises(AssertionError):  # NEW
            NonnegMean(N=4.5).trunc_mix_beta(np.array([1.0, 0.0]))  # NEW
        with pytest.raises(MemoryError):  # NEW
            NonnegMean(u=2.0, t=0.5, max_safe_dim=4).trunc_mix_beta(np.array([0.5, 1.0, 1.5, 0.5, 1.0]))  # NEW

    def test_trunc_mix_beta_binomial(self):  # NEW
        """Test TruncMix Beta-Binomial against exact Beta-Binomial/Hypergeometric posterior."""

        def _exact_bb_bets(x, N, a1, a2):  # NEW
            """Independent exact oracle using scipy.stats.betabinom and hypergeom."""
            x = np.asarray(x, dtype=float)  # NEW
            J = np.arange(N + 1)  # NEW
            prior_pmf = sp.stats.betabinom.pmf(J, N, a1, a2)  # NEW
            prior_pmf[J < int(N / 2)] = 0.0  # NEW
            expected = np.zeros(len(x))  # NEW
            j_t = 0  # NEW
            for j, x_val in enumerate(x):  # NEW
                t_adj = (N * 0.5 - j_t) / (N - j)  # NEW
                if t_adj <= 0.0 or t_adj >= 1.0:  # NEW
                    break  # NEW
                post = prior_pmf * sp.stats.hypergeom.pmf(j_t, N, J, j)  # NEW
                C = post.sum()  # NEW
                eta_j = np.dot((J - j_t) / (N - j), post) / C if C > 0 else t_adj  # NEW
                expected[j] = (eta_j - t_adj) / (t_adj * (1.0 - t_adj)) if eta_j > t_adj else 0.0  # NEW
                j_t += int(x_val == 1.0)  # NEW
            return expected  # NEW

        # 1. Exact oracle on even N (full population exhaustion) and odd N  # NEW
        cases = [  # NEW
            (10, [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]),  # even N, list input, n == N  # NEW
            (15, np.array([0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])),  # odd N  # NEW
        ]  # NEW
        for N_val, x_val in cases:  # NEW
            for prior in [(1.0, 1.0), (0.1, 17.9)]:  # NEW
                est = NonnegMean(N=N_val, u=1.0, t=0.5, prior=prior)  # NEW
                bets = est.trunc_mix_beta_binomial(x_val)  # NEW
                expected = _exact_bb_bets(x_val, N_val, *prior)  # NEW
                np.testing.assert_allclose(bets, expected, rtol=1e-9, atol=1e-11)  # NEW

        # 2. Stress test: larger WoR population, predictability, admissibility, betting_mart  # NEW
        rng = np.random.default_rng(42)  # NEW
        x_big = rng.choice([0.0, 1.0], size=200, p=[0.35, 0.65])  # NEW
        test_big = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_beta_binomial, N=500, u=1.0, t=0.5)  # NEW
        bets_big = test_big.trunc_mix_beta_binomial(x_big)  # NEW
        _, _, _, m_big = test_big.sjm(500, 0.5, x_big)  # NEW
        assert np.all(np.isfinite(bets_big))  # NEW
        assert np.all((bets_big >= 0.0) & (bets_big <= 1.0 / m_big + 1e-12))  # NEW
        p_big, p_hist = test_big.betting_mart(x_big)  # NEW
        assert np.all(np.isfinite(p_hist)) and p_big < 0.05  # NEW

        x_alt = x_big.copy()  # NEW
        x_alt[-1] = 1.0 - x_alt[-1]  # NEW
        np.testing.assert_array_equal(bets_big[:-1], test_big.trunc_mix_beta_binomial(x_alt)[:-1])  # NEW

        # 3. Boundary termination: all-1s and all-0s  # NEW
        test_end = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_beta_binomial, N=10, u=1.0, t=0.5)  # NEW
        bets_ones = test_end.trunc_mix_beta_binomial(np.ones(10))  # NEW
        np.testing.assert_array_equal(bets_ones[5:], 0.0)  # NEW
        assert test_end.betting_mart(np.ones(10))[1][-1] == 0.0  # NEW

        bets_zeros = test_end.trunc_mix_beta_binomial(np.zeros(10))  # NEW
        np.testing.assert_array_equal(bets_zeros[5:], 0.0)  # NEW
        np.testing.assert_almost_equal(test_end.betting_mart(np.zeros(10))[0], 1.0)  # NEW

        # 4. Input validation and edge cases  # NEW
        assert len(NonnegMean(N=10).trunc_mix_beta_binomial(np.array([]))) == 0  # NEW
        with pytest.raises(ValueError):  # NEW
            NonnegMean(N=np.inf).trunc_mix_beta_binomial(np.array([1.0, 0.0]))  # NEW
        with pytest.raises(ValueError):  # NEW
            NonnegMean(N=10).trunc_mix_beta_binomial(np.array([1.0, 0.5, 0.0]))  # NEW
        with pytest.raises(ValueError):  # NEW
            NonnegMean(N=10, u=2.0).trunc_mix_beta_binomial(np.array([1.0, 0.0]))  # NEW
        with pytest.raises(ValueError):  # NEW
            NonnegMean(N=10, t=0.4).trunc_mix_beta_binomial(np.array([1.0, 0.0]))  # NEW
        with pytest.raises(ValueError):  # NEW
            NonnegMean(N=10, prior=(0.0, 1.0)).trunc_mix_beta_binomial(np.array([1.0, 0.0]))  # NEW
        with pytest.raises(AssertionError):  # NEW
            NonnegMean(N=3).trunc_mix_beta_binomial(np.array([1.0, 0.0, 1.0, 0.0]))  # NEW
        with pytest.raises(AssertionError):  # NEW
            NonnegMean(N=4.5).trunc_mix_beta_binomial(np.array([1.0, 0.0]))  # NEW

    def test_trunc_mix_dirichlet(self):  # NEW
        """Test TruncMix Dirichlet against closed-form initial bet, 2D quadrature oracle, and WoR stress tests."""
        from scipy import integrate  # NEW
        from shangrla.core.truncmix_helpers import _calculate_RIP_null  # NEW

        # 1. Exact closed-form initial bet (t_adj == 0.5) & asymmetric (a_ones, a_zeros, a_halves) ordering  # NEW
        init_bets = {}  # NEW
        for prior in [(0.1, 15.9, 4.0), (2.0, 3.0, 2.0), (2.0, 8.0, 1.0), (2.0, 1.0, 8.0)]:  # NEW
            a1, a0, ah = prior  # NEW
            d = a1 + a0 + ah  # NEW
            b_half = ah / d  # NEW
            b_one = (a1 / d) * sp.special.betaincc(a1 + 1.0, a0, 0.5) / sp.special.betaincc(a1, a0, 0.5)  # NEW
            b_zero = 1.0 - b_one - b_half  # NEW
            expected_lam0 = max(0.0, 2.0 * (b_one - b_zero) / (b_one + b_zero))  # NEW
            est = NonnegMean(N=100, u=1.0, t=0.5, prior=prior)  # NEW
            bet0 = est.trunc_mix_dirichlet([1.0])[0]  # also checks Python list input  # NEW
            np.testing.assert_allclose(bet0, expected_lam0, rtol=1e-6, atol=1e-8)  # NEW
            init_bets[prior] = bet0  # NEW
        # Higher weight on 0s must yield a strictly smaller initial bet than higher weight on 0.5s  # NEW
        assert init_bets[(2.0, 8.0, 1.0)] < init_bets[(2.0, 1.0, 8.0)]  # NEW

        # 2. Multi-step 2D simplex quadrature oracle and RIP null constraint checks  # NEW
        N_small = 20  # NEW
        prior_smooth = (2.0, 3.0, 2.0)  # NEW
        x_small = np.array([1.0, 0.5, 0.0, 1.0, 0.5])  # NEW
        est_quad = NonnegMean(N=N_small, u=1.0, t=0.5, prior=prior_smooth, n_nodes=40)  # NEW
        est_def = NonnegMean(N=N_small, u=1.0, t=0.5, prior=prior_smooth, n_nodes=15)  # NEW
        bets_quad = est_quad.trunc_mix_dirichlet(x_small)  # NEW
        bets_def = est_def.trunc_mix_dirichlet(x_small)  # NEW

        expected_small = np.zeros(len(x_small))  # NEW
        j_t, k_t, u_t = 0, 0, 0  # NEW
        _, _, _, m_small = est_quad.sjm(N_small, 0.5, x_small)  # NEW
        for j, x_val in enumerate(x_small):  # NEW
            a1, a0, ah = prior_smooth[0] + j_t, prior_smooth[1] + k_t, prior_smooth[2] + u_t  # NEW
            t_adj = m_small[j]  # NEW
            w_max = min(1.0, 2.0 * (1.0 - t_adj))  # NEW
            lo_p1 = lambda w, ta=t_adj: max(0.0, ta - 0.5 * w)  # NEW
            hi_p1 = lambda w: 1.0 - w  # NEW
            dens = lambda p1, w, a1=a1, a0=a0, ah=ah: (p1 ** (a1 - 1)) * ((1 - w - p1) ** (a0 - 1)) * (w ** (ah - 1))  # NEW
            C_ex, _ = integrate.dblquad(dens, 0.0, w_max, lo_p1, hi_p1, epsabs=1e-6, epsrel=1e-6)  # NEW
            E1_ex, _ = integrate.dblquad(lambda p1, w: p1 * dens(p1, w), 0.0, w_max, lo_p1, hi_p1, epsabs=1e-6, epsrel=1e-6)  # NEW
            Eh_ex, _ = integrate.dblquad(lambda p1, w: w * dens(p1, w), 0.0, w_max, lo_p1, hi_p1, epsabs=1e-6, epsrel=1e-6)  # NEW
            b_ex = np.array([E1_ex / C_ex, 1.0 - (E1_ex + Eh_ex) / C_ex, Eh_ex / C_ex])  # NEW
            mu_null = _calculate_RIP_null(b_ex, j_t, k_t, N_small - j)  # NEW
            np.testing.assert_almost_equal(np.sum(mu_null), 1.0, decimal=10)  # NEW
            assert np.all(mu_null >= -1e-12)  # NEW
            np.testing.assert_almost_equal(mu_null[0] + 0.5 * mu_null[2], t_adj, decimal=10)  # NEW
            expected_small[j] = max(0.0, (b_ex[0] / mu_null[0]) - (b_ex[1] / mu_null[1]))  # NEW
            j_t += int(x_val == 1.0)  # NEW
            k_t += int(x_val == 0.0)  # NEW
            u_t += int(x_val == 0.5)  # NEW

        np.testing.assert_allclose(bets_quad, expected_small, rtol=1e-3, atol=1e-3)  # NEW
        np.testing.assert_allclose(bets_def, expected_small, rtol=5e-3, atol=5e-3)  # NEW

        # 3. Stress tests across varying 0.5 proportions and population sizes  # NEW
        rng = np.random.default_rng(42)  # NEW
        for N_val, p_half in [(500, 0.0), (500, 0.25), (1000, 0.75), (200, 1.0)]:  # NEW
            p_rem = 1.0 - p_half  # NEW
            x_stress = rng.choice([0.0, 0.5, 1.0], size=150, p=[0.25 * p_rem, p_half, 0.75 * p_rem])  # NEW
            test = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_dirichlet, N=N_val, u=1.0, t=0.5)  # NEW
            bets = test.trunc_mix_dirichlet(x_stress)  # NEW
            _, _, _, m_stress = test.sjm(N_val, 0.5, x_stress)  # NEW
            assert np.all(np.isfinite(bets))  # NEW
            assert np.all((bets >= 0.0) & (bets <= 1.0 / m_stress + 1e-12))  # NEW
            p_val, p_hist = test.betting_mart(x_stress)  # NEW
            assert np.all(np.isfinite(p_hist))  # NEW
            if p_half == 1.0:  # NEW
                np.testing.assert_almost_equal(p_val, 1.0)  # NEW
            elif p_half <= 0.25:  # NEW
                assert p_val < 0.05  # NEW

        # Predictability check  # NEW
        x_alt = x_stress.copy()  # NEW
        x_alt[-1] = 1.0 if x_alt[-1] != 1.0 else 0.0  # NEW
        np.testing.assert_array_equal(bets[:-1], test.trunc_mix_dirichlet(x_alt)[:-1])  # NEW

        # 4. WoR boundary termination when t_adj <= 0 or t_adj >= 1  # NEW
        test_end = NonnegMean(test=NonnegMean.betting_mart, bet=NonnegMean.trunc_mix_dirichlet, N=10, u=1.0, t=0.5)  # NEW
        x_hi = np.array([1.0] * 6 + [0.0] * 4)  # NEW
        bets_hi = test_end.trunc_mix_dirichlet(x_hi)  # NEW
        np.testing.assert_array_equal(bets_hi[5:], 0.0)  # NEW
        assert test_end.betting_mart(x_hi)[1][-1] == 0.0  # NEW

        x_lo = np.array([0.0] * 6 + [1.0] * 4)  # NEW
        bets_lo = test_end.trunc_mix_dirichlet(x_lo)  # NEW
        np.testing.assert_array_equal(bets_lo[5:], 0.0)  # NEW
        np.testing.assert_almost_equal(test_end.betting_mart(x_lo)[0], 1.0)  # NEW

        # 5. Input validation and edge cases  # NEW
        assert len(NonnegMean(N=10).trunc_mix_dirichlet(np.array([]))) == 0  # NEW
        with pytest.raises(ValueError):  # NEW
            NonnegMean(N=np.inf).trunc_mix_dirichlet(np.array([1.0, 0.5, 0.0]))  # NEW
        with pytest.raises(ValueError):  # NEW
            NonnegMean(N=10).trunc_mix_dirichlet(np.array([1.0, 0.3, 0.0]))  # NEW
        with pytest.raises(ValueError):  # NEW
            NonnegMean(N=10, u=2.0).trunc_mix_dirichlet(np.array([1.0, 0.5, 0.0]))  # NEW
        with pytest.raises(ValueError):  # NEW
            NonnegMean(N=10, t=0.4).trunc_mix_dirichlet(np.array([1.0, 0.5, 0.0]))  # NEW
        with pytest.raises(ValueError):  # NEW
            NonnegMean(N=10, prior=(0.1, 0.0, 4.0)).trunc_mix_dirichlet(np.array([1.0, 0.5, 0.0]))  # NEW
        with pytest.raises(AssertionError):  # NEW
            NonnegMean(N=3).trunc_mix_dirichlet(np.array([1.0, 0.5, 0.0, 1.0]))  # NEW
        with pytest.raises(AssertionError):  # NEW
            NonnegMean(N=4.5).trunc_mix_dirichlet(np.array([1.0, 0.5]))  # NEW
    
##########################################################################################
if __name__ == "__main__":
    sys.exit(pytest.main(["-qq"], plugins=None))
