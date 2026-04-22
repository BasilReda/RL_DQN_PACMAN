import numpy as np
color = np.array([210 , 164 , 74]).mean()   # this is the color of the background we want to remov
## next function all it do it make shape simpler so the NN can process it faster
def preprocess_state(state):

    image = state[1:176:2 , : :2] #i cropped the bottom of the game because its not needed and skipped pixels to reduce size without effecting the NN performance
    image = image.mean(axis = 2) #convert to gray scale and drop the rgb ## also can do it as numpy array because gym observation returns numpy array
    image[image == color] = 0 # set background to 0
    image = (image - 128)/128 - 1  # normalize the image to -1 to 1
    image = np.expand_dims(image , axis = 2) # add one more dimension to fit the NN input (1 , 88 , 80 ,1)
    return image
