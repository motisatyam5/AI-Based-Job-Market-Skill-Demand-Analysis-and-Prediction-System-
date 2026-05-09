import pandas as pd

def skill_clustering(df_skills):

    # =============================
    # 🔥 ADVANCED DOMAIN CLUSTERS
    # =============================
    cluster_map = {

        "Data Science / Analytics": [
            'python','r','sql','data analysis','data science','machine learning','deep learning',
            'nlp','computer vision','pandas','numpy','scikit-learn','tensorflow','pytorch',
            'matplotlib','seaborn','statsmodels','xgboost','lightgbm',
            'excel','power bi','tableau','looker','qlikview'
        ],

        "Data Engineering / Big Data": [
            'hadoop','spark','pyspark','kafka','airflow','etl','data warehousing',
            'snowflake','bigquery','redshift','databricks'
        ],

        "Web Development": [
            'html','css','javascript','typescript','react','angular','vue','next js',
            'node js','express js','jquery','bootstrap','sass','tailwind','redux'
        ],

        "Programming / Backend": [
            'java','c','c++','c#','go','golang','rust','scala','kotlin','swift','php','ruby',
            '.net','spring','spring boot','django','flask','fastapi','laravel','asp.net',
            'microservices','rest api','graphql','system design','oop',
            'data structures','algorithms','hibernate','struts'
        ],

        "Cloud / DevOps": [
            'aws','azure','gcp','google cloud','cloud computing','cloud architecture',
            'docker','kubernetes','jenkins','gitlab ci','ci/cd','terraform','ansible',
            'linux','shell scripting','nagios','prometheus'
        ],

        "Database": [
            'mysql','postgresql','mongodb','oracle','sqlite','redis','cassandra',
            'dynamodb','firebase','mariadb','neo4j'
        ],

        "Testing / QA": [
            'selenium','cypress','junit','testng','automation testing','manual testing',
            'load testing','performance testing'
        ],

        "Networking / Security": [
            'networking','cyber security','penetration testing','ethical hacking',
            'firewall','vpn','siem','soc','ids','ips'
        ],

        "Mobile Development": [
            'android','ios','react native','flutter','xamarin'
        ],

        "Tools / Collaboration": [
            'git','github','bitbucket','jira','confluence'
        ],

        "Enterprise / CRM": [
            'sap','salesforce','servicenow','oracle erp'
        ],

        "Emerging Tech": [
            'blockchain','web3','iot','robotics','ar','vr'
        ]
    }

    # =============================
    # 🔥 PRIORITY MATCHING LOGIC
    # =============================
    result = []

    for skill in df_skills['skills_list'].unique():
        assigned = "Other"

        for cluster, skills in cluster_map.items():
            if skill in skills:
                assigned = cluster
                break

        result.append((skill, assigned))

    return pd.DataFrame(result, columns=['skills_list', 'cluster'])