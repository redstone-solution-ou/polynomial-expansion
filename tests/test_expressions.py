"""Tests of the expressions of polynomial expansion: the notation rules, the monomials and the display."""
import time

from polynomial_expansion.expressions import (POINT, PRIME, Power, Sum, Term, atoms,
                                              hashed_points, is_prime, is_zero, merge_count, monomial,
                                              monomial_term, polynomial_text, polynomial_value, sum_of,
                                              term, text, value)

X, Y, Z = Power("x", 1), Power("y", 1), Power("z", 1)
X_MINUS_1 = Sum((Term(1, (X,)), Term(-1, ())))
X_PLUS_1 = Sum((Term(1, (X,)), Term(1, ())))


def test_a_factor_1_goes_away_and_a_sum_of_one_term_gives_its_factors_to_the_product():
    assert term(1, [1, X, 1]) == Term(1, (X,))
    assert term(-1, [3, Sum((Term(-1, (2, X)),))]) == Term(1, (3, 2, X))
    assert term(1, [X, Sum(())]) == Term(1, (X, 0))


def test_a_term_plus_a_sum_gives_its_terms_to_the_sum_and_a_term_minus_a_sum_stays():
    assert sum_of([Term(1, (X_MINUS_1,)), Term(1, (2,))]) == Sum((Term(1, (X,)), Term(-1, ()), Term(1, (2,))))
    assert sum_of([Term(-1, (X_MINUS_1,))]).terms == (Term(-1, (X_MINUS_1,)),)
    assert sum_of([Term(1, (0, X))]).terms == (Term(1, (0, X)),)


def test_the_merge_count_counts_the_products_of_numbers_and_of_powers_of_one_variable():
    assert merge_count([3, 8, X]) == 1
    assert merge_count([X, X, Power("x", 2), Y]) == 2
    assert merge_count([2, 3, 5, X, Y, Y, Z]) == 3
    assert merge_count([24, Power("x", 3), Y]) == 0


def test_a_monomial_is_a_coefficient_and_the_exponents_of_x_y_and_z():
    assert monomial(-1, [3, X, 8, Power("x", 2), Z]) == (-24, (3, 0, 1))
    assert monomial(1, []) == (1, (0, 0, 0))
    assert monomial_term(-1, (2, 1, 0)) == Term(-1, (Power("x", 2), Y))
    assert monomial_term(0, (1, 0, 0)) == Term(1, (0, X))
    assert atoms(Term(1, (3, X_MINUS_1, X))) == [3, X]
    assert is_zero(Term(1, (0, X))) and not is_zero(Term(1, (2, X)))


def test_the_display_puts_the_numbers_first_then_the_variables_then_the_sums():
    x_minus_8 = Sum((Term(1, (X,)), Term(-1, (8,))))
    assert text(Sum((Term(1, (X, 3, 8)), Term(-1, (3, X, X)), Term(1, (Power("x", 2), X))))) == "3*8x - 3x*x + x^2*x"
    assert text(Sum((Term(1, (Power("x", 2), x_minus_8)), Term(-1, (3, X_MINUS_1, x_minus_8))))) == \
        "x^2(x - 8) - 3(x - 1)(x - 8)"
    assert text(Sum((Term(1, (2, X, Y, 3, X, Z)),))) == "2*3x*xyz"
    assert text(Sum((Term(1, ()), Term(-1, ()), Term(1, (0, X))))) == "1 - 1 + 0x"
    assert text(Sum((Term(-1, (X_MINUS_1, x_minus_8)),))) == "-(x - 1)(x - 8)"
    assert text(Sum(())) == "0"


def test_the_text_of_a_polynomial_orders_its_terms_by_degree_then_by_x_y_z():
    assert polynomial_text({(0, 0, 0): -24, (1, 0, 0): 35, (3, 0, 0): 1, (2, 0, 0): -12}) == "x^3 - 12x^2 + 35x - 24"
    assert polynomial_text({(0, 2, 0): -2, (1, 1, 0): -5, (2, 0, 0): 3, (1, 0, 1): 1}) == "3x^2 - 5xy + xz - 2y^2"


def test_a_sum_that_occurs_many_times_in_an_expression_gets_its_value_once():
    nested, expected = X_PLUS_1, 1_234_567_891 + 1
    for _ in range(6):
        nested, expected = Sum((Term(1, (nested,) * 12), Term(1, ()))), (pow(expected, 12, PRIME) + 1) % PRIME
    start = time.process_time()
    assert value(nested) == expected
    assert time.process_time() - start < 0.1


def test_the_value_at_the_point_is_the_value_of_the_polynomial_modulo_the_prime():
    product = Sum((Term(1, (X_MINUS_1, Sum((Term(1, (X,)), Term(1, ()))))),))
    assert value(product) == polynomial_value({(2, 0, 0): 1, (0, 0, 0): -1}) != polynomial_value({(2, 0, 0): 1})
    assert value(Sum((Term(-1, (3, Power("y", 2), Z)),))) == (-3 * 987_654_323 ** 2 * 555_555_557) % PRIME
    assert value(Sum(())) == polynomial_value({}) == 0


def test_the_value_at_a_point_modulo_a_prime():
    expression = Sum((Term(1, (X_MINUS_1, X_PLUS_1, X_PLUS_1)), Term(-1, (3, 5, Y))))
    assert value(expression, {"x": 5, "y": 7, "z": 11}, 101) == (4 * 6 ** 2 - 15 * 7) % 101
    x, y = POINT["x"], POINT["y"]
    assert value(expression) == ((x - 1) * pow(x + 1, 2, PRIME) - 15 * y) % PRIME


def test_the_prime_test_refuses_the_strong_pseudoprimes_to_the_first_13_prime_bases():
    assert [number for number in range(60) if is_prime(number)] == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41,
                                                                     43, 47, 53, 59]
    assert is_prime(2 ** 61 - 1) and is_prime(2 ** 127 - 1) and not is_prime((2 ** 61 - 1) * (2 ** 127 - 1))
    assert not any(is_prime(number) for number in [561, 3215031751, 3825123056546413051, 318665857834031151167461,
                                                   3317044064679887385961981])


def test_a_hash_of_a_text_gives_a_prime_of_128_bits_and_points_below_it():
    prime, points = hashed_points("STEP: x = 2")
    assert prime.bit_length() == 128 and is_prime(prime) and len(points) == 2
    assert all(0 <= coordinate < prime for point in points for coordinate in point.values())
    assert hashed_points("STEP: x = 2") == (prime, points) != hashed_points("STEP: x = 3")
    assert len({hashed_points(f"STEP: x = {number}")[0] for number in range(20)}) == 20
