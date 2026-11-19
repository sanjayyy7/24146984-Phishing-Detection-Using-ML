from __future__ import annotations
import argparse
import math
import platform
import re
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,

                             precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, StratifiedGroupKFold,

                                     train_test_split, GroupShuffleSplit,

                                     GridSearchCV)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'datasets'
RESULTS_DIR = ROOT / 'results'
SEED = 42
PHI_MAX_ROWS = 40000
PHISHING_WORDS = ('login', 'verify', 'secure', 'account', 'update', 'signin',

                  'bank', 'password', 'confirm', 'wallet', 'payment')
PHIUSIIL_ATTACKER_CONTROLLABLE = {k: True for k in (

    'url_length', 'hostname_length', 'path_length', 'query_length',

    'dot_count', 'hyphen_count', 'slash_count', 'digit_count',

    'at_count', 'question_count', 'equal_count', 'percent_count',

    'underscore_count', 'subdomain_proxy', 'uses_https',

    'host_is_ipv4', 'suspicious_word_count', 'url_entropy',

)}
WEBSITES_ATTACKER_CONTROLLABLE = {

    'having_IP_Address': True,

    'URL_Length': True,

    'Shortining_Service': True,

    'having_At_Symbol': True,

    'double_slash_redirecting': True,

    'Prefix_Suffix': True,

    'having_Sub_Domain': True,

    'SSLfinal_State': False,

    'Domain_registeration_length': False,

    'Favicon': True,

    'port': True,

    'HTTPS_token': True,

    'Request_URL': True,

    'URL_of_Anchor': True,

    'Links_in_tags': True,

    'SFH': True,

    'Submitting_to_email': True,

    'Abnormal_URL': True,

    'Redirect': True,

    'on_mouseover': True,

    'RightClick': True,

    'popUpWidnow': True,

    'Iframe': True,

    'age_of_domain': False,

    'DNSRecord': False,

    'web_traffic': False,

    'Page_Rank': False,

    'Google_Index': False,

    'Links_pointing_to_page': False,

    'Statistical_report': False,

}
RQ4_THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70)
RQ4_MAX_VALIDATION_FPR = 0.05
