import unittest
from fractions import Fraction as F

from silvergdlab.core import (
    QSqrt2, RHO, SQRT2, census_worst, const_ratio, const_schedule,
    effective_exponent, f_value, optimal_const_step, oracle_grid_schedule,
    poly_factor, randomized_worst, run_fixed, run_policy, silver_schedule,
    sup_grid_1d, sup_ratio_sc,
)

GRID = [F(0), F(1, 4), F(1, 2), F(1)]


class TestQSqrt2(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(SQRT2 * SQRT2, QSqrt2(2))
        self.assertEqual(RHO * QSqrt2(-1, 1), QSqrt2(1))  # (1+sqrt2)(sqrt2-1)=1
        self.assertEqual(RHO ** 2, QSqrt2(3, 2))
        self.assertEqual(QSqrt2(3, 2) / RHO, RHO)

    def test_exact_sign_and_order(self):
        self.assertEqual(QSqrt2(7, -5).sign(), -1)   # 7 < 5*sqrt2 = 7.07..
        self.assertEqual(QSqrt2(17, -12).sign(), 1)  # 17 > 12*sqrt2 = 16.97..
        self.assertTrue(QSqrt2(3, -2) > 0)           # 3 > 2*sqrt2
        self.assertTrue(SQRT2 > F(7, 5))
        self.assertTrue(SQRT2 < F(3, 2))


class TestSilverSchedule(unittest.TestCase):
    def test_lengths_and_palindrome(self):
        for k in range(1, 6):
            s = silver_schedule(k)
            self.assertEqual(len(s), 2 ** k - 1)
            self.assertEqual(s, s[::-1])

    def test_first_schedules(self):
        self.assertEqual(silver_schedule(1), [SQRT2])
        self.assertEqual(silver_schedule(2), [SQRT2, QSqrt2(2), SQRT2])
        self.assertEqual(silver_schedule(3)[3], QSqrt2(2, 1))  # middle 2+sqrt2

    def test_p_at_lambda_1(self):
        # p_k(1) = -rho^{-k} exactly
        for k in range(1, 6):
            self.assertEqual(poly_factor(silver_schedule(k), F(1)), -(RHO ** (-k)))

    def test_middle_step_is_max(self):
        for k in range(2, 6):
            s = silver_schedule(k)
            self.assertEqual(max(s), s[len(s) // 2])

    def test_sup_decreases_and_beats_const1(self):
        prev = None
        for k in range(2, 6):
            sv, _ = sup_grid_1d(silver_schedule(k), 512)
            cv, _ = sup_grid_1d(const_schedule(1, 2 ** k - 1), 512)
            self.assertTrue(sv < cv)
            if prev is not None:
                self.assertTrue(sv < prev)
            prev = sv

    def test_effective_exponent_approaches_silver_rate(self):
        vals = [sup_grid_1d(silver_schedule(k), 512)[0].to_float()
                for k in range(1, 6)]
        exps = [effective_exponent(vals[i], vals[i + 1]) for i in range(4)]
        # s = log2(1+sqrt2) ~ 1.2716; grid exponents decrease toward it
        self.assertTrue(all(e > 1.2716 for e in exps))
        self.assertTrue(exps[-1] < 1.30)
        self.assertTrue(exps[-1] < exps[0])


class TestFixedScheduleModel(unittest.TestCase):
    def test_product_identity(self):
        lams = [F(1, 4), F(1, 2), F(1)]
        x0 = [F(1), F(2), F(-1)]
        x, _ = run_fixed(lams, x0, silver_schedule(3))
        for i in range(3):
            self.assertEqual(x[i], poly_factor(silver_schedule(3), lams[i]) * x0[i])

    def test_lambda_zero_coordinate_invariant(self):
        x, fv = run_fixed([F(0), F(1)], [F(5), F(1)], const_schedule(1, 3))
        self.assertEqual(x[0], F(5))
        self.assertEqual(fv, F(0))

    def test_const1_1d_exact(self):
        # lambda=1/4, h=1, T=3: x=(3/4)^3, f=1/2 * 1/4 * (3/4)^6
        x, fv = run_fixed([F(1, 4)], [F(1)], const_schedule(1, 3))
        self.assertEqual(x[0], F(27, 64))
        self.assertEqual(fv, F(1, 8) * F(3, 4) ** 6)

    def test_census_worst_silver_coarse_grid(self):
        # On the coarse census lambda>=1/4 the worst instance is lambda=(1,1,1)
        # and silver T=7 loses to const h=1 (exponential regime, see README).
        sw, sarg = census_worst(
            lambda l: run_fixed(l, [1] * len(l), silver_schedule(3))[1], GRID)
        cw, _ = census_worst(
            lambda l: run_fixed(l, [1] * len(l), const_schedule(1, 7))[1], GRID)
        self.assertEqual(sarg, (F(1), F(1), F(1)))
        self.assertEqual(sw, QSqrt2(F(297, 2), -105))
        self.assertEqual(cw, F(14348907, 2147483648))
        self.assertTrue(sw > cw)


class TestAdaptivePolicies(unittest.TestCase):
    def test_bb_1d_identifies_lambda_exactly(self):
        # After one step the secant estimate is exactly 1/lambda.
        x, fv, steps = run_policy([F(1, 4)], [F(1)], 2, "bb")
        self.assertEqual(steps, [F(1), F(4)])
        self.assertEqual(x, [F(0)])
        self.assertEqual(fv, F(0))

    def test_linesearch_1d_one_step(self):
        x, fv, steps = run_policy([F(1, 4)], [F(1)], 1, "linesearch")
        self.assertEqual(steps, [F(4)])
        self.assertEqual(fv, F(0))

    def test_bb_census_beats_silver_and_linesearch_T7(self):
        bw, barg = census_worst(
            lambda l: run_policy(l, [1] * len(l), 7, "bb")[1], GRID)
        lw, _ = census_worst(
            lambda l: run_policy(l, [1] * len(l), 7, "linesearch")[1], GRID)
        sw, _ = census_worst(
            lambda l: run_fixed(l, [1] * len(l), silver_schedule(3))[1], GRID)
        self.assertEqual(barg, (F(1, 4), F(1, 2), F(1)))
        self.assertTrue(bw < lw)          # greedy exact line search loses to BB
        self.assertTrue(QSqrt2(bw) < sw)  # finite-spectrum census: BB crushes silver
        self.assertTrue(bw < F(1, 1000000))

    def test_gradratio_policy_fails(self):
        # Naive gradient-ratio adaptivity stalls: census worst stays > 3/16 at T=7.
        gw, _ = census_worst(
            lambda l: run_policy(l, [1] * len(l), 7, "gradratio")[1], GRID)
        self.assertTrue(gw > F(3, 16))

    def test_flip_policy_reasonable(self):
        fw, _ = census_worst(
            lambda l: run_policy(l, [1] * len(l), 7, "flip")[1], GRID)
        self.assertEqual(fw, F(540156782252196025, 4722366482869645213696))
        self.assertTrue(fw < F(1, 1000))


class TestOracleAndRandomized(unittest.TestCase):
    def test_oracle_T3_beats_silver_on_grid(self):
        v, steps, lam = oracle_grid_schedule(
            3, [F(1, 2), F(1), F(3, 2), F(2), F(5, 2), F(3)], 128)
        self.assertEqual(steps, (F(1), F(2), F(3)))
        self.assertEqual(v, F(3932824428225, 140737488355328))
        sv, _ = sup_grid_1d(silver_schedule(2), 128)
        self.assertTrue(QSqrt2(v) < sv)

    def test_oracle_T7_schedule_beats_silver_on_grid(self):
        # Schedule found by exhaustive oracle search (see bench table 5);
        # here only its grid sup is re-verified exactly.
        steps = [F(1), F(1), F(2), F(3), F(3), F(3), F(3)]
        v, lam = sup_grid_1d(steps, 32)
        sv, _ = sup_grid_1d(silver_schedule(3), 32)
        self.assertEqual(lam, F(1, 32))
        self.assertTrue(QSqrt2(v) < sv)

    def test_randomized_mix_beats_both_deterministic(self):
        A, B = const_schedule(1, 3), [F(3, 2), F(2), F(3, 2)]
        mix, lam = randomized_worst([A, B], [F(1, 2), F(1, 2)], 256)
        only_a, _ = randomized_worst([A, B], [F(1), F(0)], 256)
        only_b, _ = randomized_worst([A, B], [F(0), F(1)], 256)
        self.assertEqual(only_b, F(1, 16))
        self.assertTrue(mix < only_a)
        self.assertTrue(mix < only_b)
        self.assertEqual(lam, F(29, 256))


class TestStronglyConvex(unittest.TestCase):
    def test_optimal_const_step_and_ratio(self):
        self.assertEqual(optimal_const_step(F(1, 4)), F(8, 5))
        self.assertEqual(const_ratio(F(1, 4), 15),
                         F(205891132094649, 931322574615478515625))
        # ratio attained at both endpoints lambda=mu and lambda=1
        h = optimal_const_step(F(1, 16))
        for lam in (F(1, 16), F(1)):
            self.assertEqual(poly_factor(const_schedule(h, 15), lam) ** 2,
                             const_ratio(F(1, 16), 15))

    def test_silver_vs_const_depends_on_kappa(self):
        # kappa=4: optimal constant step crushes silver at T=15.
        sv, _ = sup_ratio_sc(silver_schedule(4), F(1, 4))
        self.assertTrue(sv > QSqrt2(const_ratio(F(1, 4), 15)))
        # kappa=64: silver beats the optimal constant step at T=15.
        sv, slam = sup_ratio_sc(silver_schedule(4), F(1, 64))
        self.assertEqual(slam, F(1, 64))
        self.assertTrue(sv < QSqrt2(const_ratio(F(1, 64), 15)))


class TestFValue(unittest.TestCase):
    def test_f_value_exact(self):
        self.assertEqual(f_value([F(1, 2), F(1)], [F(2), F(1)]), F(3, 2))


if __name__ == "__main__":
    unittest.main()
