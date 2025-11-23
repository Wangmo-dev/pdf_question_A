# auth.py
import streamlit_authenticator as st_auth
import yaml
from yaml.loader import SafeLoader
import os

def get_authenticator():
    with open('users.yaml') as file:
        config = yaml.load(file, Loader=SafeLoader)

    authenticator = st_auth.Authenticate(
        config['credentials'],
        config['cookie']['name'],
        config['cookie']['key'],
        config['cookie']['expiry_days']
    )
    return authenticator