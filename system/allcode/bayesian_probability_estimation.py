"""
Simple Bayesian Theorem Implementation

This module demonstrates the basic Bayes' Theorem with practical examples:
- Medical diagnosis
- Email spam detection
- Weather prediction
- Simple probability calculations

Bayes' Theorem: P(A|B) = P(B|A) * P(A) / P(B)

Author: Generated for educational purposes
Date: September 8, 2025
"""

import numpy as np


class SimpleBayesianCalculator:
    """
    A simple class for basic Bayesian theorem calculations
    """
    
    def __init__(self):
        pass
    
    def bayes_theorem(self, prior_prob, likelihood, evidence):
        """
        Calculate Bayes' Theorem: P(H|E) = P(E|H) * P(H) / P(E)
        
        Args:
            prior_prob: P(H) - Prior probability of hypothesis
            likelihood: P(E|H) - Likelihood of evidence given hypothesis  
            evidence: P(E) - Marginal probability of evidence
            
        Returns:
            posterior: P(H|E) - Posterior probability
        """
        posterior = (likelihood * prior_prob) / evidence
        return posterior
    
    def medical_diagnosis_example(self):
        """
        Example: Medical test for a rare disease
        """
        print("=" * 50)
        print("MEDICAL DIAGNOSIS EXAMPLE")
        print("=" * 50)
        
        # Given information
        disease_prevalence = 0.01  # 1% of population has the disease
        test_sensitivity = 0.95    # 95% chance test is positive if disease present
        test_specificity = 0.95    # 95% chance test is negative if no disease
        
        print(f"Disease prevalence: {disease_prevalence * 100}%")
        print(f"Test sensitivity: {test_sensitivity * 100}%")
        print(f"Test specificity: {test_specificity * 100}%")
        
        # Calculate P(positive test)
        prob_positive_with_disease = test_sensitivity * disease_prevalence
        prob_positive_without_disease = (1 - test_specificity) * (1 - disease_prevalence)
        prob_positive_test = prob_positive_with_disease + prob_positive_without_disease
        
        print(f"\nP(positive test) = {prob_positive_test:.4f}")
        
        # Apply Bayes' theorem
        posterior_prob = self.bayes_theorem(
            prior_prob=disease_prevalence,
            likelihood=test_sensitivity,
            evidence=prob_positive_test
        )
        
        print(f"\nIf test is POSITIVE:")
        print(f"P(disease | positive test) = {posterior_prob:.4f} or {posterior_prob * 100:.2f}%")
        print(f"P(no disease | positive test) = {1 - posterior_prob:.4f} or {(1 - posterior_prob) * 100:.2f}%")
        
        return posterior_prob
    
    def spam_detection_example(self):
        """
        Example: Email spam detection
        """
        print("\n" + "=" * 50)
        print("EMAIL SPAM DETECTION EXAMPLE")
        print("=" * 50)
        
        # Given information
        spam_rate = 0.4           # 40% of emails are spam
        word_in_spam = 0.8        # 80% of spam emails contain the word "FREE"
        word_in_normal = 0.1      # 10% of normal emails contain the word "FREE"
        
        print(f"Spam rate: {spam_rate * 100}%")
        print(f"P('FREE' in spam email): {word_in_spam * 100}%")
        print(f"P('FREE' in normal email): {word_in_normal * 100}%")
        
        # Calculate P(word "FREE" appears)
        prob_word = word_in_spam * spam_rate + word_in_normal * (1 - spam_rate)
        
        print(f"\nP('FREE' appears) = {prob_word:.4f}")
        
        # Apply Bayes' theorem
        prob_spam_given_word = self.bayes_theorem(
            prior_prob=spam_rate,
            likelihood=word_in_spam,
            evidence=prob_word
        )
        
        print(f"\nIf email contains 'FREE':")
        print(f"P(spam | 'FREE') = {prob_spam_given_word:.4f} or {prob_spam_given_word * 100:.2f}%")
        print(f"P(normal | 'FREE') = {1 - prob_spam_given_word:.4f} or {(1 - prob_spam_given_word) * 100:.2f}%")
        
        return prob_spam_given_word
    
    def weather_prediction_example(self):
        """
        Example: Weather prediction
        """
        print("\n" + "=" * 50)
        print("WEATHER PREDICTION EXAMPLE")
        print("=" * 50)
        
        # Given information
        prob_rain = 0.3           # 30% chance of rain on any day
        prob_clouds_if_rain = 0.9 # 90% chance of clouds if it rains
        prob_clouds_if_no_rain = 0.4  # 40% chance of clouds if no rain
        
        print(f"P(rain) = {prob_rain * 100}%")
        print(f"P(clouds | rain) = {prob_clouds_if_rain * 100}%")
        print(f"P(clouds | no rain) = {prob_clouds_if_no_rain * 100}%")
        
        # Calculate P(clouds)
        prob_clouds = prob_clouds_if_rain * prob_rain + prob_clouds_if_no_rain * (1 - prob_rain)
        
        print(f"\nP(clouds) = {prob_clouds:.4f}")
        
        # Apply Bayes' theorem
        prob_rain_given_clouds = self.bayes_theorem(
            prior_prob=prob_rain,
            likelihood=prob_clouds_if_rain,
            evidence=prob_clouds
        )
        
        print(f"\nIf it's cloudy:")
        print(f"P(rain | clouds) = {prob_rain_given_clouds:.4f} or {prob_rain_given_clouds * 100:.2f}%")
        print(f"P(no rain | clouds) = {1 - prob_rain_given_clouds:.4f} or {(1 - prob_rain_given_clouds) * 100:.2f}%")
        
        return prob_rain_given_clouds
    
    def simple_coin_example(self):
        """
        Example: Fair vs biased coin
        """
        print("\n" + "=" * 50)
        print("COIN FLIP EXAMPLE")
        print("=" * 50)
        
        # Two hypotheses: fair coin vs biased coin
        prob_fair_coin = 0.5      # 50% chance coin is fair
        prob_heads_if_fair = 0.5  # 50% chance of heads if fair
        prob_heads_if_biased = 0.8  # 80% chance of heads if biased
        
        print(f"P(fair coin) = {prob_fair_coin * 100}%")
        print(f"P(biased coin) = {(1 - prob_fair_coin) * 100}%")
        print(f"P(heads | fair) = {prob_heads_if_fair * 100}%")
        print(f"P(heads | biased) = {prob_heads_if_biased * 100}%")
        
        # Calculate P(heads)
        prob_heads = prob_heads_if_fair * prob_fair_coin + prob_heads_if_biased * (1 - prob_fair_coin)
        
        print(f"\nP(heads) = {prob_heads:.4f}")
        
        # Apply Bayes' theorem for both hypotheses
        prob_fair_given_heads = self.bayes_theorem(
            prior_prob=prob_fair_coin,
            likelihood=prob_heads_if_fair,
            evidence=prob_heads
        )
        
        prob_biased_given_heads = self.bayes_theorem(
            prior_prob=(1 - prob_fair_coin),
            likelihood=prob_heads_if_biased,
            evidence=prob_heads
        )
        
        print(f"\nAfter observing HEADS:")
        print(f"P(fair | heads) = {prob_fair_given_heads:.4f} or {prob_fair_given_heads * 100:.2f}%")
        print(f"P(biased | heads) = {prob_biased_given_heads:.4f} or {prob_biased_given_heads * 100:.2f}%")
        
        return prob_fair_given_heads, prob_biased_given_heads
    
    def custom_calculation(self, prior_prob, likelihood, evidence):
        """
        Perform a custom Bayes' theorem calculation
        """
        print("\n" + "=" * 50)
        print("CUSTOM CALCULATION")
        print("=" * 50)
        
        print(f"Prior probability P(H): {prior_prob}")
        print(f"Likelihood P(E|H): {likelihood}")
        print(f"Evidence P(E): {evidence}")
        
        posterior = self.bayes_theorem(prior_prob, likelihood, evidence)
        
        print(f"\nPosterior probability P(H|E): {posterior:.4f} or {posterior * 100:.2f}%")
        
        return posterior


def demonstrate_simple_bayes():
    """
    Run all simple Bayesian examples
    """
    calculator = SimpleBayesianCalculator()
    
    print("SIMPLE BAYESIAN THEOREM DEMONSTRATIONS")
    print("=" * 60)
    
    # Run all examples
    calculator.medical_diagnosis_example()
    calculator.spam_detection_example()
    calculator.weather_prediction_example()
    calculator.simple_coin_example()
    
    # Custom example
    print("\n" + "=" * 50)
    print("TRY YOUR OWN CALCULATION")
    print("=" * 50)
    print("Example: P(H) = 0.2, P(E|H) = 0.7, P(E) = 0.4")
    calculator.custom_calculation(0.2, 0.7, 0.4)
    
    print("\n" + "=" * 60)
    print("BAYESIAN THEOREM FORMULA:")
    print("P(H|E) = P(E|H) × P(H) / P(E)")
    print("")
    print("Where:")
    print("- P(H|E) = Posterior probability (what we want to find)")
    print("- P(E|H) = Likelihood (probability of evidence given hypothesis)")
    print("- P(H) = Prior probability (initial belief)")
    print("- P(E) = Evidence (total probability of observing the evidence)")
    print("=" * 60)


if __name__ == "__main__":
    demonstrate_simple_bayes()
