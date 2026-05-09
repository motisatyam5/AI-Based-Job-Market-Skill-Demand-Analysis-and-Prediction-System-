import pandas as pd
import re

# =====================================
# VALID SKILLS
# =====================================
VALID_SKILLS = [
'python','java','c','c++','c#','go','golang','rust','scala','kotlin','swift',
'typescript','javascript','php','ruby','r','matlab','perl',
'html','css','sass','bootstrap','tailwind','react','angular','vue','next js',
'node js','express js','jquery','redux',
'django','flask','spring','spring boot','laravel','asp.net','fastapi',
'hibernate','struts',
'sql','mysql','postgresql','mongodb','oracle','sqlite','redis','cassandra',
'dynamodb','firebase','mariadb','neo4j',
'data analysis','data science','machine learning','deep learning','nlp',
'computer vision','pandas','numpy','scikit-learn','tensorflow','pytorch',
'matplotlib','seaborn','statsmodels','xgboost','lightgbm',
'hadoop','spark','pyspark','kafka','airflow','etl','data warehousing',
'snowflake','bigquery','redshift','databricks',
'aws','azure','gcp','google cloud','cloud computing','cloud architecture',
'docker','kubernetes','jenkins','gitlab ci','ci/cd','terraform','ansible',
'linux','shell scripting','nagios','prometheus',
'git','github','bitbucket','jira','confluence',
'excel','power bi','tableau','looker','qlikview','sap bi',
'android','ios','react native','flutter','xamarin',
'selenium','cypress','junit','testng','automation testing','manual testing',
'load testing','performance testing',
'networking','cyber security','penetration testing','ethical hacking',
'firewall','vpn','siem','soc','ids','ips',
'rest api','graphql','microservices','system design','oop',
'data structures','algorithms',
'sap','salesforce','servicenow','oracle erp',
'blockchain','web3','iot','robotics','ar','vr'
]

# =====================================
# CLEAN TEXT
# =====================================
def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r'[^a-zA-Z0-9\s\.+#]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# =====================================
# ADVANCED NORMALIZATION
# =====================================
def normalize_skill(skill):
    skill = skill.lower().strip()

    replacements = {
        'structured query language': 'sql',
        'sql server': 'sql',
        'pl sql': 'sql',
        'python3': 'python',
        'python programming': 'python',
        'core java': 'java',
        'advanced java': 'java',
        'js': 'javascript',
        'nodejs': 'node js',
        'node.js': 'node js',
        'expressjs': 'express js',
        'reactjs': 'react',
        'react.js': 'react',
        'angularjs': 'angular',
        'ml': 'machine learning',
        'data analyst': 'data analysis',
        'data analytics': 'data analysis',
        'data scientist': 'data science',
        'advanced excel': 'excel',
        'microsoft excel': 'excel',
        'ms excel': 'excel',
        'powerbi': 'power bi',
        'amazon web services': 'aws',
        'aws cloud': 'aws',
        'microsoft azure': 'azure',
        'google cloud platform': 'gcp',
        'k8s': 'kubernetes',
        'postgres': 'postgresql',
        'mongo db': 'mongodb',
        '.net core': '.net',
        '.net framework': '.net',
        'dot net': '.net',
        'restful api': 'rest api'
    }

    if skill in replacements:
        return replacements[skill]

    return skill

# =====================================
# MAIN FUNCTION
# =====================================
def extract_skills(df):
    df = df.copy()

    df['skills'] = df['skills'].astype(str).str.lower()

    # =====================================
    # SMART EXTRACTION
    # =====================================
    def smart_extract(text):
        text = clean_text(text)
        found = set()

        # exact match
        for skill in VALID_SKILLS:
            if skill in text:
                found.add(skill)

        # 🔥 STRICT TOKEN FILTER
        tokens = re.findall(r'\b[a-zA-Z][a-zA-Z0-9\+\#\.]{2,}\b', text)

        for token in tokens:
            if token in VALID_SKILLS:
                found.add(token)

        return list(found)

    df['skills_list'] = df['skills'].apply(smart_extract)

    # =====================================
    # EXPLODE
    # =====================================
    df = df.explode('skills_list')

    df['skills_list'] = df['skills_list'].astype(str)

    # =====================================
    # CLEAN FILTER
    # =====================================
    df = df[
        (df['skills_list'] != "nan") &
        (df['skills_list'] != "") &
        (df['skills_list'].str.len() > 2) &
        (df['skills_list'].str.len() < 30) &
        (~df['skills_list'].str.contains("http", na=False)) &
        (~df['skills_list'].str.contains("www", na=False))
    ]

    # =====================================
    # NORMALIZATION
    # =====================================
    df['skills_list'] = df['skills_list'].apply(normalize_skill)

    # =====================================
    # FINAL STRICT FILTER
    # =====================================
    df = df[
        df['skills_list'].isin(VALID_SKILLS)
    ]

    # =====================================
    # REMOVE DUPLICATES
    # =====================================
    if 'jobid' in df.columns:
        df = df.drop_duplicates(subset=['jobid','skills_list'])
    else:
        df = df.drop_duplicates(subset=['skills_list'])

    return df[['year','skills_list']]