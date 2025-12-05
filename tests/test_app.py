"""
Tests for the Iris Species Classifier prediction functionality.
"""
import sys
import os

# Add the app directory to the path so we can import predict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

from predict import predict, predict_proba, SPECIES_NAMES


class TestPredict:
    """Test cases for the predict function."""
    
    def test_predict_returns_valid_species(self):
        """Test that predict returns a valid species name."""
        # Sample Iris setosa measurements
        features = [5.1, 3.5, 1.4, 0.2]
        result = predict(features)
        
        assert result in SPECIES_NAMES, f"Expected one of {SPECIES_NAMES}, got {result}"
    
    def test_predict_setosa(self):
        """Test prediction for typical Setosa measurements."""
        # Typical Setosa: small petals
        features = [5.1, 3.5, 1.4, 0.2]
        result = predict(features)
        
        assert result == "setosa", f"Expected 'setosa', got {result}"
    
    def test_predict_versicolor(self):
        """Test prediction for typical Versicolor measurements."""
        # Typical Versicolor: medium petals
        features = [6.0, 2.7, 4.5, 1.5]
        result = predict(features)
        
        assert result == "versicolor", f"Expected 'versicolor', got {result}"
    
    def test_predict_virginica(self):
        """Test prediction for typical Virginica measurements."""
        # Typical Virginica: large petals
        features = [6.5, 3.0, 5.5, 2.0]
        result = predict(features)
        
        assert result == "virginica", f"Expected 'virginica', got {result}"


class TestPredictProba:
    """Test cases for the predict_proba function."""
    
    def test_predict_proba_returns_all_species(self):
        """Test that predict_proba returns probabilities for all species."""
        features = [5.1, 3.5, 1.4, 0.2]
        result = predict_proba(features)
        
        assert set(result.keys()) == set(SPECIES_NAMES), \
            f"Expected keys {SPECIES_NAMES}, got {list(result.keys())}"
    
    def test_predict_proba_values_sum_to_one(self):
        """Test that probabilities sum to approximately 1."""
        features = [5.1, 3.5, 1.4, 0.2]
        result = predict_proba(features)
        
        total = sum(result.values())
        assert abs(total - 1.0) < 0.001, f"Expected probabilities to sum to 1, got {total}"
    
    def test_predict_proba_values_are_valid(self):
        """Test that all probability values are between 0 and 1."""
        features = [5.1, 3.5, 1.4, 0.2]
        result = predict_proba(features)
        
        for species, prob in result.items():
            assert 0 <= prob <= 1, f"Probability for {species} is {prob}, expected 0-1"