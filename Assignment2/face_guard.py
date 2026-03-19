"""
face_guard.py

Combined enrollment + recognition for EE782 AI Room Guard.
"""
import os
import time
import argparse
import pickle
from glob import glob
from collections import deque
import numpy as np
import cv2
import face_recognition

EMB_FILE = "embeddings.pkl"
LOG_FILE = "events.log"
SNAP_DIR = "snapshots"

# Recognition tuning
THRESHOLD = 0.4
SMOOTH_WINDOW = 5
ACTION_COOLDOWN = 5.0  # seconds 

def tts_say(text):
    try:
        import pyttsx3
    except Exception:
        return
    try:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        try:
            engine.stop()
        except Exception:
            pass
        del engine
    except Exception:
        pass

def load_embeddings(path=EMB_FILE):
    if os.path.exists(path):
        with open(path, "rb") as f:
            raw = pickle.load(f)
        return {name: [np.array(e) for e in arr] for name, arr in raw.items()}
    return {}

def save_embeddings(db, path=EMB_FILE):
    serial = {name: [e.tolist() for e in arr] for name, arr in db.items()}
    with open(path, "wb") as f:
        pickle.dump(serial, f)
    print(f"[+] saved embeddings to {path}")

def log_event(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(LOG_FILE) or ".", exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"{ts} {msg}\n")
    print(f"[LOG] {ts} {msg}")

def get_face_embeddings_from_image(path):
    img = face_recognition.load_image_file(path)
    locs = face_recognition.face_locations(img)
    if not locs:
        print(f"[!] no face in {path}")
        return None
    encs = face_recognition.face_encodings(img, locs)
    if not encs:
        print(f"[!] couldn't encode {path}")
        return None
    if len(locs) > 1:
        areas = [ (b-t)*(r-l) for (t,r,b,l) in locs ]
        idx = int(np.argmax(areas))
        return encs[idx]
    return encs[0]

def enroll_from_dir(name, images_dir):
    imgs = sorted(glob(os.path.join(images_dir, "*.*")))
    embeddings = []
    for p in imgs:
        enc = get_face_embeddings_from_image(p)
        if enc is not None:
            embeddings.append(enc)
            print(f"[+] got embedding from {p}")
    return embeddings

def capture_images_from_webcam(name, out_dir="captures", num=6, delay=0.8):
    os.makedirs(out_dir, exist_ok=True)
    winname = "Enroll - Webcam"
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] cannot open webcam")
        return []
    print(f"[i] Press SPACE to capture. Need {num} images. Press q to quit early.")
    cnt = 0
    paths = []
    while cnt < num:
        ret, frame = cap.read()
        if not ret:
            break
        disp = frame.copy()
        cv2.putText(disp, f"{name}: {cnt}/{num} - SPACE capture, q quit", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        cv2.imshow(winname, disp)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(' '):
            fname = os.path.join(out_dir, f"{name}_{int(time.time())}_{cnt}.jpg")
            cv2.imwrite(fname, frame)
            paths.append(fname)
            print(f"[+] saved {fname}")
            cnt += 1
            time.sleep(delay)
        elif k == ord('q'):
            break

    cap.release()
    try:
        cv2.destroyWindow(winname)
    except Exception:
        pass
    cv2.destroyAllWindows()
    for _ in range(5):
        cv2.waitKey(1)
        time.sleep(0.02)
    return paths

def enroll_interactive(name, images_dir=None, webcam=False, num=6):
    if webcam:
        img_paths = capture_images_from_webcam(name, out_dir="captures", num=num)
        embeddings = []
        for p in img_paths:
            e = get_face_embeddings_from_image(p)
            if e is not None:
                embeddings.append(e)
    elif images_dir:
        embeddings = enroll_from_dir(name, images_dir)
    else:
        print("[!] must provide --images_dir or --webcam for enrollment")
        return False

    if not embeddings:
        print("[!] no embeddings collected")
        return False

    db = load_embeddings()
    db.setdefault(name, [])
    db[name].extend([e for e in embeddings])
    save_embeddings(db)
    log_event(f"ENROLL name={name} images={len(embeddings)}")
    return True

def match_embedding(emb, db):
    best_name = None
    best_dist = float("inf")
    for name, arr in db.items():
        for e in arr:
            d = np.linalg.norm(emb - e)
            if d < best_dist:
                best_dist = float(d)
                best_name = name
    return best_name, best_dist

def majority_vote(queue):
    if not queue:
        return None
    counts = {}
    for x in queue:
        counts[x] = counts.get(x, 0) + 1
    return max(counts, key=counts.get)

def save_snapshot(frame, label):
    os.makedirs(SNAP_DIR, exist_ok=True)
    fname = os.path.join(SNAP_DIR, f"{label}_{int(time.time())}.jpg")
    cv2.imwrite(fname, frame)
    return fname

def show_unlocked_screen(name, frame=None, timeout=None):
    w = 800
    h = 400
    winname = "UNLOCKED - Press any key to exit"
    canvas = 255 * np.ones((h, w, 3), dtype=np.uint8)
    title = "ACCESS GRANTED"
    subtitle = f"Welcome, {name}"
    cv2.putText(canvas, title, (30, 120), cv2.FONT_HERSHEY_DUPLEX, 2.0, (0,160,0), 4)
    cv2.putText(canvas, subtitle, (30, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,120,0), 3)
    if frame is not None:
        try:
            thumb = cv2.resize(frame, (200,200))
            canvas[160:360, 560:760] = thumb
        except Exception:
            pass

    cv2.namedWindow(winname, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(winname, canvas)

    start = time.time()
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k != 255:  # any key
            break
        if timeout is not None and (time.time() - start) > timeout:
            break

    try:
        cv2.destroyWindow(winname)
    except Exception:
        pass
    cv2.destroyAllWindows()
    for _ in range(5):
        cv2.waitKey(1)
        time.sleep(0.02)

def recognize_loop(exit_on_trusted=True):
    db = load_embeddings()
    if not db:
        print("[!] no enrolled people found. Enroll first.")
        return
    print(f"[i] loaded enrolled: {list(db.keys())}")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] cannot open webcam")
        return

    recent = deque(maxlen=SMOOTH_WINDOW)
    last_action = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        small = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb)
        encs = face_recognition.face_encodings(rgb, locs)
        labels_in_frame = []

        for (t,r,b,l), enc in zip(locs, encs):
            top, right, bottom, left = [v*2 for v in (t,r,b,l)]
            name, dist = match_embedding(enc, db)
            if dist is not None and dist < THRESHOLD:
                label = f"{name} ({dist:.2f})"
                idlabel = name
            else:
                label = f"Unknown ({dist:.2f})" if dist is not None else "Unknown"
                idlabel = "Unknown"
            labels_in_frame.append(idlabel)
            color = (0,255,0) if idlabel != "Unknown" else (0,0,255)
            cv2.rectangle(frame, (left,top), (right,bottom), color, 2)
            cv2.putText(frame, label, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        if any(l != "Unknown" for l in labels_in_frame):
            recent.append(next(l for l in labels_in_frame if l != "Unknown"))
        elif labels_in_frame:
            recent.append("Unknown")

        if len(recent) >= SMOOTH_WINDOW:
            voted = majority_vote(list(recent))
            now = time.time()
            if voted != "Unknown" and now - last_action > ACTION_COOLDOWN:
                msg = f"Welcome trusted: {voted}"
                print("[ACTION]", msg)
                log_event(msg)
                tts_say(f"Welcome {voted}")
                fname = save_snapshot(frame, voted)
                log_event(f"SNAPSHOT {fname}")
                last_action = now

                if exit_on_trusted:
                    cap.release()  # release before showing GUI
                    show_unlocked_screen(voted, frame=frame)
                    print("[SYSTEM] Trusted user detected. System unlocked. Exiting recognition.")
                    return
            elif voted == "Unknown" and now - last_action > ACTION_COOLDOWN:
                msg = "Unrecognized person detected"
                print("[ACTION]", msg)
                log_event(msg)
                tts_say("Unrecognized person detected")
                fname = save_snapshot(frame, "unknown")
                log_event(f"SNAPSHOT {fname}")
                last_action = now

        cv2.imshow("Face Guard - Press 'q' to quit, 'e' to enroll quick", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord('e'):
            tmp = "temp_enroll.jpg"
            cv2.imwrite(tmp, frame)
            print("[i] saved temporary capture for enroll:", tmp)
            name = input("Name to enroll from this capture: ").strip()
            enc = get_face_embeddings_from_image(tmp)
            if enc is not None:
                db2 = load_embeddings()
                db2.setdefault(name, []).append(enc)
                save_embeddings(db2)
                log_event(f"ENROLL_QUICK name={name}")
                print("[+] enrolled quick capture for", name)
                db = load_embeddings()
            else:
                print("[!] no face found in quick capture")

    cap.release()
    cv2.destroyAllWindows()
    for _ in range(5):
        cv2.waitKey(1)
        time.sleep(0.02)

def interactive_mode():
    print("Interactive mode: press 'e' to enroll (webcam), 'r' to recognize (run once), 'q' to quit.")
    while True:
        choice = input("(e/r/q) > ").strip().lower()
        if choice == 'e':
            name = input("Name to enroll: ").strip()
            m = input("Images dir (leave blank to use webcam): ").strip()
            if m:
                ok = enroll_interactive(name, images_dir=m, webcam=False)
            else:
                n = input("How many webcam captures? [6] ").strip()
                try:
                    n = int(n)
                except:
                    n = 6
                ok = enroll_interactive(name, webcam=True, num=n)
            print("Enroll done:", ok)
        elif choice == 'r':
            print("[i] Starting recognition. Press 'q' in video window to stop; it will return to this menu after trusted/quit.")
            recognize_loop(exit_on_trusted=True)
            print("[i] Returned from recognition. Press 'r' to run again.")
        elif choice == 'q':
            break
        else:
            print("unknown choice")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["enroll", "recognize", "interactive"], default="interactive")
    parser.add_argument("--name", help="Name for enrollment")
    parser.add_argument("--images_dir", help="Directory with images to enroll")
    parser.add_argument("--webcam", action="store_true", help="Use webcam for enrollment")
    parser.add_argument("--num", type=int, default=6, help="Number of webcam captures when enrolling")
    parser.add_argument("--no_exit_on_trusted", action="store_true", help="Do not exit when trusted user is seen")
    args = parser.parse_args()

    exit_on_trusted = not args.no_exit_on_trusted

    if args.mode == "enroll":
        if not args.name:
            print("Provide --name for enrollment")
            return
        ok = enroll_interactive(args.name, images_dir=args.images_dir, webcam=args.webcam, num=args.num)
        if ok:
            print("[+] Enrollment complete.")
    elif args.mode == "recognize":
        recognize_loop(exit_on_trusted=exit_on_trusted)
    else:
        interactive_mode()

if __name__ == "__main__":
    main()
