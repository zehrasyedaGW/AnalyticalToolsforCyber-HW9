import pandas as pd
import numpy as np
from urllib.parse import urlparse

def calculate_entropy(domain):
    if not domain:
        return 0.0
    p = np.array([domain.count(c) for c in set(domain)])
    p = p / p.sum()
    return -np.sum(p * np.log2(p))

def extract_features(domain):
    features = {}
    features['domain_length'] = len(domain)
    features['entropy'] = calculate_entropy(domain)
    features['num_digits'] = sum(c.isdigit() for c in domain)
    features['num_hyphens'] = domain.count('-')
    features['num_dots'] = domain.count('.')
    features['vowel_ratio'] = sum(1 for c in domain.lower() if c in 'aeiou') / len(domain) if domain else 0
    features['consonant_ratio'] = sum(1 for c in domain.lower() if c in 'bcdfghjklmnpqrstvwxyz') / len(domain) if domain else 0
    return features

def to_feature_df(domains):
    features_list = [extract_features(domain) for domain in domains]
    return pd.DataFrame(features_list)