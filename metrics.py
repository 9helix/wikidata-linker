def accuracy(true_y,pred_y,dataset_size):
    return round((true_y == pred_y).sum()/dataset_size*100,2)