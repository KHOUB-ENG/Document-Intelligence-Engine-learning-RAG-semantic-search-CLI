"""Tests for the cosine-similarity maths at the heart of the search."""

import numpy as np

from engine.search import cosine_similarity


def test_identical_vectors_score_one():
    matrix = np.array([[1.0, 2.0, 3.0]])
    score = cosine_similarity(matrix, np.array([1.0, 2.0, 3.0]))[0]
    assert score == np.float64(score)  # scalar
    assert abs(score - 1.0) < 1e-9


def test_orthogonal_vectors_score_zero():
    matrix = np.array([[1.0, 0.0]])
    score = cosine_similarity(matrix, np.array([0.0, 1.0]))[0]
    assert abs(score - 0.0) < 1e-9


def test_opposite_vectors_score_minus_one():
    matrix = np.array([[1.0, 1.0]])
    score = cosine_similarity(matrix, np.array([-1.0, -1.0]))[0]
    assert abs(score - (-1.0)) < 1e-9


def test_magnitude_does_not_matter():
    # Cosine similarity depends on direction, not length.
    matrix = np.array([[2.0, 0.0], [10.0, 0.0]])
    scores = cosine_similarity(matrix, np.array([1.0, 0.0]))
    assert np.allclose(scores, [1.0, 1.0])


def test_zero_vector_does_not_crash():
    matrix = np.array([[0.0, 0.0], [1.0, 1.0]])
    scores = cosine_similarity(matrix, np.array([1.0, 1.0]))
    assert scores[0] == 0.0            # zero row → defined as 0, no divide-by-zero
    assert abs(scores[1] - 1.0) < 1e-9


def test_ranking_orders_by_similarity():
    # A vector pointing mostly "up" should rank the up-ish row highest.
    matrix = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    scores = cosine_similarity(matrix, np.array([1.0, 0.0]))
    assert np.argmax(scores) == 0
    assert scores[1] > scores[2]
