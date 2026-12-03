import cv2
import numpy as np

CHESSBOARD_SIZE = (9, 6)   
SQUARE_SIZE_MM = 25.00     

SIDE_BY_SIDE_MODE = True
CAM_INDEX = 1

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Titik objek 3D dalam satuan milimeter (mm)
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE_MM

objpoints = []
imgpoints_left = []
imgpoints_right = []

if SIDE_BY_SIDE_MODE:
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
else:
    cap_left = cv2.VideoCapture(0)
    cap_right = cv2.VideoCapture(1)
    cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap_right.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Arahkan papan catur (9x6, 25mm) ke kedua lensa.")
print("Tekan [SPACE] untuk ambil gambar (min. 15 sampel). Tekan [Q] untuk proses kalibrasi.")
count = 0

while True:
    if SIDE_BY_SIDE_MODE:
        ret, frame = cap.read()
        if not ret:
            print("Gagal membaca kamera HBV-1780-2!")
            break
        h, w, _ = frame.shape
        frameL = frame[:, :w // 2]
        frameR = frame[:, w // 2:]
    else:
        retL, frameL = cap_left.read()
        retR, frameR = cap_right.read()
        if not retL or not retR:
            break

    grayL = cv2.cvtColor(frameL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(frameR, cv2.COLOR_BGR2GRAY)

    ret_cL, cornersL = cv2.findChessboardCorners(grayL, CHESSBOARD_SIZE, None)
    ret_cR, cornersR = cv2.findChessboardCorners(grayR, CHESSBOARD_SIZE, None)

    visL, visR = frameL.copy(), frameR.copy()
    if ret_cL:
        cv2.drawChessboardCorners(visL, CHESSBOARD_SIZE, cornersL, ret_cL)
    if ret_cR:
        cv2.drawChessboardCorners(visR, CHESSBOARD_SIZE, cornersR, ret_cR)

    combined = np.hstack((visL, visR))
    cv2.putText(combined, f"Sampel: {count} | SPACE: Capture | Q: Kalibrasi", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
    cv2.imshow("Kalibrasi Stereo HBV-1780-2", combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord(' ') and ret_cL and ret_cR:
        cornersL2 = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria)
        cornersR2 = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria)
        objpoints.append(objp)
        imgpoints_left.append(cornersL2)
        imgpoints_right.append(cornersR2)
        count += 1
        print(f"Sampel ke-{count} tersimpan.")
    elif key == ord('q'):
        break

if SIDE_BY_SIDE_MODE:
    cap.release()
else:
    cap_left.release()
    cap_right.release()
cv2.destroyAllWindows()

if count >= 5:
    print("Menghitung kalibrasi stereo...")
    img_shape = grayL.shape[::-1]

    _, mtxL, distL, _, _ = cv2.calibrateCamera(objpoints, imgpoints_left, img_shape, None, None)
    _, mtxR, distR, _, _ = cv2.calibrateCamera(objpoints, imgpoints_right, img_shape, None, None)

    flags = cv2.CALIB_FIX_INTRINSIC
    ret, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_left, imgpoints_right,
        mtxL, distL, mtxR, distR, img_shape,
        criteria=criteria, flags=flags
    )

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(mtxL, distL, mtxR, distR, img_shape, R, T)
    mapL1, mapL2 = cv2.initUndistortRectifyMap(mtxL, distL, R1, P1, img_shape, cv2.CV_16SC2)
    mapR1, mapR2 = cv2.initUndistortRectifyMap(mtxR, distR, R2, P2, img_shape, cv2.CV_16SC2)

    np.savez("stereo_params.npz",
             mtxL=mtxL, distL=distL, mtxR=mtxR, distR=distR,
             R=R, T=T, P1=P1, P2=P2, Q=Q,
             mapL1=mapL1, mapL2=mapL2, mapR1=mapR1, mapR2=mapR2)
    print(f"Kalibrasi berhasil! RMS Error: {ret:.4f} | Baseline: {abs(T[0][0]):.2f} mm")
    print("Parameter disimpan ke 'stereo_params.npz'.")
else:
    print("Sampel kurang dari 5, kalibrasi dibatalkan.")