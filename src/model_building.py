import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
import os
import logging
import yaml
import pickle


log_dir='log'
os.makedirs(log_dir,exist_ok=True)

logger=logging.getLogger('model_building')
logger.setLevel('DEBUG')

console_handler=logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler_path=os.path.join(log_dir,'model_building.log')
file_handler=logging.FileHandler(file_handler_path)
file_handler.setLevel('DEBUG')


formatter=logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)
def load_data(data):
    try:
        df=pd.read_csv(data)
        logger.debug('Dataset loaded successfully with %s shape',df.shape)
        return df
    except FileNotFoundError as e:
        logger.debug('File not found %s',e)
        raise
    except Exception as e:
        logger.debug('Unexcepted error occure %s',e)
        raise
# def model_train(X_train,y_train,params):
     
def model_train(X_train,y_train,params):
    try:
        logger.debug('Model training start with parameters %s',params)
        clf = GradientBoostingClassifier(**params)
        logger.debug('Model training started.')
        clf.fit(X_train, y_train)

        logger.debug('Model training completed successfully')
        return clf

    except Exception as e:
        logger.error('Error during model training: %s', e)
        raise

def save_model(clf,file_path):
    try:
        # Ensure the directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'wb') as file:
            pickle.dump(clf, file)
        logger.debug('Model saved to %s', file_path)
    except FileNotFoundError as e:
        logger.error('File path not found: %s', e)
        raise
    except Exception as e:
        logger.error('Error occurred while saving the model: %s', e)
        raise


def main():
    try:
        train_data=load_data('./data/interim/train_processed.csv')
        params={
            'n_estimators':100,
            'learning_rate':0.1,
            'max_depth':3,
            'min_samples_split':2,
            'min_samples_leaf':1,
            'subsample':1.0,
            'max_features':None,
            'random_state':42
        }
        X_train = train_data.iloc[:, :-1].values
        y_train=train_data['Churn']

        clf=model_train(X_train,y_train,params)
        save_model_path='models/model.pkl'
        save_model(clf,save_model_path)
    except Exception as e:
        logger.error('Failed to complete the model building process: %s', e)
        print(f"Error: {e}")
if __name__ == '__main__':
    main()


