import pandas as pd
import os
from sklearn.model_selection import train_test_split
import logging
import yaml

log_dict='log'
os.makedirs(log_dict,exist_ok=True)

logger = logging.getLogger('data_ingestion')
logger.setLevel('DEBUG')

console_handler=logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path=os.path.join(log_dict,'data_ingestion.log')
file_handler=logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')

formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_data(data_url: str) ->pd.DataFrame:
    """Load data from a csv file."""
    try:
        df=pd.read_csv(data_url)
        logger.debug('Data loaded from %s',data_url)
        return df
    except pd.errors.ParserError as e:
        logger.error('Failed to parse the csv file %s',e)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the data: %s',e)
        raise
def data_precossing(df:pd.DataFrame) ->pd.DataFrame:
    """Preprocess the data."""
    try:
        df.drop(columns=['customerID','gender'],inplace=True)
        df['TotalCharges']=pd.to_numeric(df['TotalCharges'],errors='coerce')
        df['TotalCharges']=df['TotalCharges'].fillna(df['TotalCharges'].median())
        mapped={
    'Yes':1,
    'No':0
}
        df['Partner']=df['Partner'].map(mapped)
        df['Dependents']=df['Dependents'].map(mapped)
        df['PhoneService']=df['PhoneService'].map(mapped)
        df['PaperlessBilling']=df['PaperlessBilling'].map(mapped)
        df['Churn']=df['Churn'].map(mapped)
        logger.debug('Preprocessing Data Complete')
        return df
    except KeyError as e:
        logger.debug('Columns is missing in DataFrame: %s',e)
        raise
    except Exception as e:
        logger.debug('Unexcepted error in DataFrame: %s',e)
        raise
def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str) -> None:
    """Saving train and test"""
    try:
        raw_data_path=os.path.join(data_path,'raw')
        os.makedirs(raw_data_path,exist_ok=True)
        train_data.to_csv(os.path.join(raw_data_path,"train_data"),index=False)
        test_data.to_csv(os.path.join(raw_data_path,"test_data"),index=False)
        logger.debug('Train and test data  to save %s',raw_data_path)
    except Exception as e:
        logger.debug('Unexcepted error in saving data %s',e)
        raise
def main():
    try:
        test_size = 0.2

        data_size = 'https://raw.githubusercontent.com/PrInCeMuRyA-01/Pipeline-practice/refs/heads/main/dataset.csv'

        df = load_data(data_size)

        final_df = data_precossing(df)

        train_data, test_data = train_test_split(
            final_df,
            test_size=test_size,
            random_state=42
        )

        save_data(train_data, test_data, data_path='./data')

    except Exception as e:
        logger.error('Failed to complete the data ingestion process: %s', e)
        print(f"Error: {e}")


if __name__ == '__main__':
    main()


    



