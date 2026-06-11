import socket
import csv
import os
import threading

HOST = "0.0.0.0"
PORT = 5000
BASE_DIR = "dataset"
EXPECTED_FIELDS = 8  # HandID,Timestamp_ms,Ax,Ay,Az,Gx,Gy,Gz

def safe_name(s: str) -> str:
    s = (s or "").strip().replace(" ", "_")
    keep = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
    return "".join([c for c in s if c in keep]) or "unknown"

def next_index(path: str, prefix: str) -> int:
    os.makedirs(path, exist_ok=True)
    files = [f for f in os.listdir(path) if f.startswith(prefix + "_") and f.endswith(".csv")]
    nums = []
    for f in files:
        try:P
            nums.append(int(f.split("_")[-1].split(".")[0]))
        except Exception:
            pass
    return (max(nums) + 1) if nums else 1

def handle_client(sock: socket.socket, addr):
    print(f"[CONNECTÉ] {addr}")
    sock.settimeout(30)

    buffer = ""
    hand_id = "UnknownHand"
    person = "unknown_person"
    word = "unknown_word"
    quality = "good"

    # 1) Read META first: META,hand,person,word,quality
    while True:
        try:
            data = sock.recv(1024)
        except socket.timeout:
            print("[INFO] Timeout avant META")
            sock.close()
            return
        except Exception as e:
            print("[ERREUR] recv META:", e)
            sock.close()
            return

        if not data:
            print("[INFO] Déconnecté avant META")
            sock.close()
            return

        buffer += data.decode("utf-8", errors="ignore")

        if "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()

            if line.startswith("META"):
                parts = line.split(",", 4)  # maxsplit=4 => keep quality intact
                if len(parts) >= 5:
                    hand_id = safe_name(parts[1])
                    person  = safe_name(parts[2])
                    word    = safe_name(parts[3])
                    quality = safe_name(parts[4]).lower()
                else:
                    print("[WARN] META ناقص، نخدم بالقيم الافتراضية")

                if quality not in ("good", "bad"):
                    quality = "good"

                print(f"[META] hand={hand_id} | person={person} | word={word} | quality={quality}")
                break
            # ignore any non-META line before META

    # 2) Prepare file path
    save_dir = os.path.join(BASE_DIR, quality, word, person)
    os.makedirs(save_dir, exist_ok=True)

    idx = next_index(save_dir, word)
    filename = os.path.join(save_dir, f"{word}_{idx:03d}.csv")

    print(f"[ENREGISTREMENT] -> {filename}")

    # 3) Write CSV and stream data
    try:
        with open(filename, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["HandID","Timestamp_ms","Ax","Ay","Az","Gx","Gy","Gz"])

            while True:
                # ensure we have at least one full line in buffer
                if "\n" not in buffer:
                    data = sock.recv(1024)
                    if not data:
                        print("[INFO] Stop (disconnect). Fichier enregistré ✅")
                        break
                    buffer += data.decode("utf-8", errors="ignore")

                # process all complete lines
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()

                    if not line:
                        continue
                    if line.startswith("META"):
                        continue
                    if line == "END":
                        print("[INFO] END reçu. Fichier enregistré ✅")
                        return

                    fields = line.split(",")
                    if len(fields) == EXPECTED_FIELDS:
                        w.writerow(fields)
    except Exception as e:
        print("[ERREUR] أثناء التسجيل:", e)
    finally:
        try:
            sock.close()
        except Exception:
            pass
        print("[CLIENT] Connexion fermée\n")

def main():
    os.makedirs(BASE_DIR, exist_ok=True)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(10)

    print(f"[SERVEUR] En écoute sur {HOST}:{PORT} ...")

    try:
        while True:
            client, addr = server.accept()
            threading.Thread(target=handle_client, args=(client, addr), daemon=True).start()
            print("[SERVEUR] En attente de la prochaine connexion...")
    except KeyboardInterrupt:
        print("\n[SERVEUR] Arrêt manuel")
    finally:
        server.close()
        print("[SERVEUR] Fermé proprement")

if __name__ == "__main__":
    main()
