import cv2
import numpy as np
from SVM.svm_from_scratch_hardmargin_no_gradient import SVM_hard_margin
import json
import HOG_COMPUTER_VISION.Hog_from_scratch as hog
import  os
from train import main as train_func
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
        extracted_features= self.extract_features(image)
        data = {
            "name":name,
            "image_matrix":image_matrix,
            "extract_features" :self.extract_features(image)
              
            
        }
        with open("C:\From Scratch\ModelsFromscratch\FACE_RECOGNITION_svm\data.js","r") as file:
            face_data = json.load(file)
            if face_data ==None:
                face_data.update(data) 
            else:
                face_data["faces"].append(data)
        return data

        with open("C:\From Scratch\ModelsFromscratch\FACE_RECOGNITION_svm\data.js","w") as f:
            json.dump(image_matrix,f,indent=4)
    def retrieve_data():
        with open("C:\From Scratch\ModelsFromscratch\FACE_RECOGNITION_svm\data.js","r") as f:
            data = json.load(f)
            return data
    def extract_features(self,frame):
        edges = hog(frame)
        return edges


        return edges
    def face_detector(self,frame):
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
        gray_frame = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        faces =  face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
             minNeighbors=5,
    minSize=(30, 30)
        )
        for x,y,w,h in faces:
            img = gray_frame[y:y+h,x:x+w]
        return [img,x,y,w,h]   

        
    # def normalize_frames(self,frame):
    #     data = self.convert_img_gray(frame)

    def scan_image(self,frame,name):
        extracted_features = hog.hog_features_extraction(name=name,cropped_frame=frame,action="scan")
        model = self.load_model(extracted_features)
        
        

    def load_model(self,features):
        filepath  = "C:\From Scratch\ModelsFromscratch\FACE_RECOGNITION_svm\trained_model\model_cofig.npz"
        if not os.path.exists(filepath):
            print("the model is not trained yet")
            print("HOLD ON!!! \n \t the model is TRAINING")
            status = self.train_model()
            if not status:
                return None
        data = np.load(filepath)
        w = data["weights"]
        b = data["bias"]
        svm_model = SVM_hard_margin()
        svm_model.w = w
        svm_model.b = b
        prediction = svm_model.predict(features)
        return prediction
                   
        swm_model = SVM_hard_margin()        
        swm_model.fit(features)
        return swm_model.predict(features)
    def train_model():
        train_func()


def main():
    FR = FACE_RECOGNITION()
    option = int(input("1.register your face \n 2.Scan your Face \n 3.Exit"))
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FPS, 2)
    if option==1:
        name = input("enter your name")
       
        frame_count = 1
        while(True):
            if frame_count == 101:
                break
            frame,ret = cap.read()
            if not ret:
                break
            cropped_frame = FR.face_detector(frame)
            frame_filename = os.path.join("dataset",f"{name}_frame_{frame_count}.jpg")
            cv2.imwrite(frame_filename,cropped_frame[0])
            frame_count+=1
            if cv2.waitKey(1) & 0xFF == ord('q') or frame_count==100:
                break

        cap.release()
        cv2.destroyAllWindows()
        hog.hog_features_extraction(name,"extract")
        w,b = FR.train_model()
    if option==2:
        while(True):
            frame,ret = cap.read()
            if not ret:
                break
            cropped_frame = FR.face_detector(frame)            
            FR.scan_image(cropped_frame)




        











        