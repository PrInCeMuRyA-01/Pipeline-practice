import pandas as pd
import logging
import yaml
import os
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

log_dict='log'
os.makedirs(log_dict,exist_ok=True)
logger=logging.getLogger('data_preproccessing')
logger.setLevel('DEBUG')
console_handler=logging.StreamHandler()
console_handler.setLevel('DEBUG')
file_path=os.path.join(log_dict,'data_preproccessing.log')
file_handler=logging.FileHandler(file_path)
file_handler.setLevel('DEBUG')
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)
logger.addHandler(console_handler)
logger.addHandler(file_handler)
def preprocessing_data(df):
    try:
        encoder=OneHotEncoder(sparse_output=False)
        cols=['Contract','InternetService','PaymentMethod','MultipleLines','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
        encoded_feature=encoder.fit_transform(df[cols])
        feature_e=pd.DataFrame(
        encoded_feature,
        columns=encoder.get_feature_names_out(cols),
        index=df.index,
        )
        df=pd.concat([df.drop(cols,axis=1),feature_e],axis=1)
        y=df['Churn']
        scaler=StandardScaler()
        scaled_feature=scaler.fit_transform(df.drop(columns=['Churn']))
        feature_scale=pd.DataFrame(
            scaled_feature,
            columns=df.columns.drop(['Churn']),
            index=df.index,
        )
        df=pd.concat([y,feature_scale],axis=1)
        return df
    except KeyError as e:
        logger.error('columns not found %s',e)
        raise
    except Exception as e:
        logger.error('error in Enconding %s',e)
def main():
    try:
        train_data=pd.read_csv('./data/raw/train_data')
        test_data=pd.read_csv('./data/raw/test_data')
        logger.debug('Data loaded successfully')
        train_prcess_data=preprocessing_data(train_data)
        train_prcess_data=preprocessing_data(test_data)
        data_path = os.path.join("./data", "interim")
        os.makedirs(data_path, exist_ok=True)
        train_prcess_data.to_csv(os.path.join(data_path, "train_processed.csv"), index=False)
        train_prcess_data.to_csv(os.path.join(data_path, "test_processed.csv"), index=False)
        
        logger.debug('Processed data saved to %s', data_path)
    except FileNotFoundError as e:
        logger.error('File not found: %s', e)
    except pd.errors.EmptyDataError as e:
        logger.error('No data: %s', e)
    except Exception as e:
        logger.error('Failed to complete the data transformation process: %s', e)
        print(f"Error: {e}")
if __name__ == '__main__':
    main()
        



    