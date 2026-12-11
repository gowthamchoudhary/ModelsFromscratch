import cv2
import numpy as np
from SVM.svm_from_scratch_hardmargin_no_gradient import SVM_hard_margin
import json
import  os

class FACE_RECOGNITION:
    def __init__(self):
        self.face_samples = None

    def convert_img_gray(self,image):
        return cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    def convert_img_matrix(self,gray_img):
        image = cv2.resize(800,600)
        pixel_matrix = np.array(image)
    def register_face_samples(self,image,name):
        
        image_matrix = self.convert_img_matrix(image)
        data = {
            "faces":[      {

            "name":name,
            "image_matrix":image_matrix
    
            }            
            ],
        }
        with open("C:\From Scratch\ModelsFromscratch\FACE_RECOGNITION_svm\data.js","r") as file:
            face_data = json.load(file)           

        with open("C:\From Scratch\ModelsFromscratch\FACE_RECOGNITION_svm\data.js","w") as f:
            json.dump(image_matrix,f,indent=4)
    def retrieve_data():
        pass
    def extract_features(self,frames):
        
    # def normalize_frames(self,frame):
    #     data = self.convert_img_gray(frame)

    def scan_image(self,frame):
        normalized_data = self.convert_img_gray()
        pred = self.load_model(normalized_data)
    def load_model(self,features):
        swm_model = SVM_hard_margin()
        extracted_features_pred = self.extract_features(frame)
        extracted_data = self.extract_features(features)
        swm_model.fit(features)
        return swm_model.predict(extracted_features_pred)



FR = FACE_RECOGNITION()
option = int(input("1.register your face \n 2.Scan your Face \n 3.Exit"))
cap = cv2.VideoCapture()
cap.set(cv2.CAP_PROP_FPS, 2)
if option==1:
    frame_count = 0
    while(True):
        frame,ret = cap.read()
        if not ret:
            break
        frame_filename = os.path.join("faces",f"frame_{frame_count}.jpg")
        cv2.imwrite(frame_filename,frame)
        frame_count+=1
        if cv2.waitKey(1) & 0xFF == ord('q') or frame_count==100:
            break
    cap.release()
    cv2.destroyAllWindows()
if option==2:
    while(True):
        frame,ret = cap.read()
        if not ret:
            break
        
        FR.scan_image(frame)

        



    



        