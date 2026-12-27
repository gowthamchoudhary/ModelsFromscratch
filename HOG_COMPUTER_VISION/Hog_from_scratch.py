
import cv2
import numpy as np


class HOG:
    def __init__(self,con=0.01,bins=9):
        self.gray_matrix = None
        self.con = con
        self.Gx = None
        self.Gy = None
        self.magnitude = None
        self.angle = None
        self.bins = bins
        self.histogram = []
        self.hog_features = []
        self.cell_Histogram = []
    def Image_processing(self,image):
        updated_img = cv2.resize(image,(128,128))
        gray_img = cv2.cvtColor(updated_img,cv2.COLOR_BGR2GRAY)
        self.gray_matrix = np.asarray(gray_img)
        return self.calculate_gradients()
    def Cell_division(self):
        cell_histogram = np.zeros((16, 16, 9), dtype=np.float32)
        for i in range(16):
            for j in range(16):
                y = i * 8
                x = j * 8
                cell_mag = self.magnitude[y:y+8, x:x+8].ravel()
                cell_ang = self.angle[y:y+8, x:x+8].ravel()
                bin_indexes = (cell_ang // 20).astype(int) % 9
                histogram = np.zeros(9, dtype=np.float32)
                for k in range(64):
                    bin_idx = bin_indexes[k]
                    histogram[bin_idx] += cell_mag[k]

                cell_histogram[i, j] = histogram
        self.cell_Histogram = cell_histogram
        self.Block_Normalization()
        return cell_histogram
    def Block_Normalization(self):
        for i in range(15):
            for j in range(15):
                block = self.cell_Histogram[i:i+2,j:j+2].ravel()
                norm = np.sqrt(np.sum(block**2)+(1e-6)**2)
                normalized_block = block/norm
                self.hog_features.append(normalized_block)
                print("the hog features are :",self.hog_features)

        return self.hog_features
    def calculate_gradients(self):
        self.Gx = np.zeros_like(self.gray_matrix, dtype=np.float32)
        self.Gy = np.zeros_like(self.gray_matrix, dtype=np.float32)
        self.Gx[:, 1:-1] = (
        self.gray_matrix[:, 2:] - self.gray_matrix[:, :-2]
        ) / 2
        self.Gy[1:-1, :] = (
    self.gray_matrix[2:, :] - self.gray_matrix[:-2, :]
) / 2
        self.Gx[[0, -1], :] = 0
        self.Gx[:, [0, -1]] = 0

        self.Gy[[0, -1], :] = 0
        self.Gy[:, [0, -1]] = 0
        self.magnitude = np.sqrt(self.Gx**2 + self.Gy**2)
        self.angle = np.degrees(np.arctan2(self.Gy, self.Gx)) % self.angle_prefered
        self.Cell_division()

        return self.magnitude, self.angle
   


def main():
    vid = cv2.VideoCapture(0)
    hog = HOG()
    if not vid.isOpened():
        print("cannot open the camera")
        exit()
    while True:
        ret,frame = vid.read()
        if not ret:
            print("it is not streaming a shit bro !!!")
       
        mag,ang = hog.Image_processing(image=frame)
        display_frame = cv2.normalize(
            mag,None,0,255,cv2.NORM_MINMAX
        ).astype(np.uint8)

        cv2.imshow("streaming",display_frame)
        if cv2.waitKey(1)==ord('q'):
            break
        
        cv2.imshow("Gradient Magnitude", display_frame)


    vid.release()
    cv2.destroyAllWindows()
    





cv2.waitKey(0)
cv2.destroyAllWindows()