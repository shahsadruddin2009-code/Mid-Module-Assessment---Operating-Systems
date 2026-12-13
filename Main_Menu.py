"""
================================================================================
MAIN APPLICATION LAUNCHER & CLIENT MANAGEMENT MENU
Module: Main_Menu.py
Author: Shahzad Sadruddin (University ID: 2518306)
================================================================================

DETAILED ARCHITECTURAL & USAGE NOTES:
-------------------------------------
1. PURPOSE:
   `Main_Menu.py` serves as the central interactive command-line menu for:
     - Multi-Client Biometric Face Recognition & ML Security System
       (`Face_Recongnition.py`)
     - Mid-Module Operating Systems Assessment: CPU Scheduling & Fixed-Partition
       Memory Allocation Simulator (`sequential.py`)

2. MULTI-CLIENT DATABASE CRUD OPERATIONS:
   Unlike single-person face scripts, this application manages a multi-client
   encrypted SQLite database (`face_system.db`). From this menu, users can:
     - [1] ADD NEW CLIENT RECORD:
           Store a new person's Full Name, Date of Birth (DOB), Identification
           Type (Government Issued ID or University ID), ID Number, Role, and
           enroll one or multiple face images (from `.jpg`, `.jpeg`, `.png`,
           `.heic`, `.mp4` files/folders or live webcam capture).
     - [2] EDIT CLIENT RECORD:
           Modify any client's Name, DOB, Government/University ID#, Role, or
           append/replace their enrolled face photos.
     - [3] DELETE CLIENT RECORD:
           Remove a client and their AES-256-GCM encrypted biometric templates
           from `face_system.db` and immediately re-train the ML classifier so
           the removed person is no longer granted access.
     - [4] VIEW ALL CLIENT RECORDS:
           Inspect all registered clients, IDs, DOBs, image counts, and ML status.
     - [5] ADD IMAGES TO CLIENT:
           Quickly enroll additional photos or live camera snapshots for an
           existing client to improve multi-angle recognition accuracy.
     - [6] TRAIN / UPDATE ML MODEL:
           Rebuild the SFace 128-D + Scikit-Learn Voting Ensemble (RBF-SVM +
           MLP Neural Network + Random Forest + OneClassSVM) + OpenCV LBPH
           models and print the OpenSSH Ed25519 / AES-256-GCM security audit.

3. RUNNING THE APPLICATIONS:
     - [7] RUN FACE RECOGNITION APPLICATION:
           Opens the live camera (Logitech C270 / USB webcam or simulation feed),
           verifies detected faces against all ML-trained database clients, and
           displays:
             * GREEN bounding box + GREEN current camera image + matched person's
               stored database portrait + Name, Government/University ID#, and DOB
               when verified.
             * RED bounding box + RED current camera image ("UNKNOWN - NOT IN DB")
               when the person does not match any registered client.
           Also starts the Live Web Dashboard (`http://127.0.0.1:8765`) with
           browser-based Add/Edit/Delete client management.
     - [9] RUN MID-MODULE ASSESSMENT + GRAPHICAL DASHBOARD & HTOP SNAPSHOT:
           Executes SJF, Priority (with ageing), FCFS, Preemptive SRTF, and
           Round Robin CPU scheduling simulations plus First-Fit and Best-Fit
           fixed-partition memory allocation, prints live `htop` memory & CPU
           bars during execution, and saves the 6-panel graphical dashboard
           (`sequential_os_dashboard.png`).
     - [10] LIVE OS GRAPHICAL DASHBOARD & LIVE HTOP MEMORY MONITOR:
           Opens the live interactive OS analytics & `htop` dashboard
           (`http://127.0.0.1:8766` + OpenCV desktop HUD) showing real-time
           memory (`RES` MB, System RAM %, Swap %) and CPU usage as simulation
           workloads execute.
     - [11] OPEN NATIVE TERMINAL HTOP (`/usr/bin/htop`):
           Launches Linux `htop` directly in the terminal to inspect live OS
           memory and process usage (press `q` or `F10` in `htop` to return).
================================================================================
"""

import importlib
import os
import sys

# Ensure imports resolve cleanly regardless of the current working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def _load_face_module():
    """Import and initialize the multi-client face recognition module."""
    face_mod = importlib.import_module("Face_Recongnition")
    face_mod.initialize_database()
    return face_mod


def _load_sequential_module():
    """Import the OS CPU scheduling, memory allocation & live htop dashboard module."""
    return importlib.import_module("sequential")


def _stop_active_operations():
    """Close any open OpenCV windows or background dashboard servers cleanly."""
    if "Face_Recongnition" in sys.modules:
        sys.modules["Face_Recongnition"].request_stop()
        sys.modules["Face_Recongnition"]._close_all_opencv_windows()
    if "sequential" in sys.modules:
        sys.modules["sequential"].request_sequential_stop()


def run_main_menu():
    """Display the unified Client CRUD, OS Graphical Analytics & Htop Launcher menu."""
    while True:
        print("\n" + "=" * 82)
        print("  MAIN MENU - BIOMETRIC FACE RECOGNITION (ML + DB) & OS HTOP ASSESSMENT")
        print("=" * 82)
        print("  CLIENT RECORDS MANAGEMENT (Add / Edit / Delete / Images)")
        print("    [1] Add New Client Record      (Name, DOB, Gov/University ID#, + Images)")
        print("    [2] Edit Client Record         (Update Name, DOB, ID#, Role, or Images)")
        print("    [3] Delete Client Record       (Remove Client & Biometrics from Database)")
        print("    [4] View All Client Records    (List Registered Database Clients)")
        print("    [5] Add Images to Client       (From Image Files/Folder or Live Camera)")
        print("    [6] Train / Update ML Model    (Rebuild Multi-Client ML & Security Audit)")
        print("-" * 82)
        print("  RUN APPLICATIONS & LIVE HTOP MONITORS")
        print("    [7] Run Face Recognition App   (Live Camera + Green/Red ML Dashboard)")
        print("    [8] Run Face Dashboard Demo    (Generate Match [GREEN] & Unknown [RED])")
        print("    [9] Run Mid-Module Assessment  (Stats + 6-Panel Chart PNG + Htop Summary)")
        print("    [10] Live OS Graphical & Htop  (Live Web :8766 + GUI + Live Memory Graph)")
        print("    [11] Open Native Terminal htop (/usr/bin/htop Live OS Memory & Processes)")
        print("    [0] Exit")
        print("=" * 82)

        try:
            choice = input("Enter your choice [1-11, or 0 to Exit]: ").strip()
        except EOFError:
            _stop_active_operations()
            print("\nExiting...")
            break
        except KeyboardInterrupt:
            _stop_active_operations()
            print("\nWindow closed therefore operation closed. Returning to Main Menu...")
            continue

        if not choice:
            continue

        try:
            if choice == "1":
                face_mod = _load_face_module()
                face_mod.cli_add_client()
            elif choice == "2":
                face_mod = _load_face_module()
                face_mod.cli_edit_client()
            elif choice == "3":
                face_mod = _load_face_module()
                face_mod.cli_delete_client()
            elif choice == "4":
                face_mod = _load_face_module()
                face_mod.cli_list_clients()
            elif choice == "5":
                face_mod = _load_face_module()
                face_mod.cli_add_images_to_existing_client()
            elif choice == "6":
                face_mod = _load_face_module()
                face_mod.train_ml_model()
                face_mod.print_security_audit_report()
            elif choice == "7":
                print("Launching Multi-Client Face Recognition Live Application...")
                face_mod = _load_face_module()
                face_mod.run_face_recognition_live()
            elif choice == "8":
                face_mod = _load_face_module()
                face_mod.generate_dashboard_verification_previews(show_window=True)
            elif choice == "9":
                print("Running Mid-Module Assessment (Stats + 6-Panel Graphical Chart + Htop)...")
                seq_mod = _load_sequential_module()
                seq_mod.run_sequential_simulation(launch_live_dashboard=False)
            elif choice == "10":
                print("Launching Live OS Graphical Dashboard & Real-Time Htop Memory Monitor...")
                seq_mod = _load_sequential_module()
                seq_mod.run_sequential_simulation(launch_live_dashboard=True)
            elif choice == "11":
                seq_mod = _load_sequential_module()
                seq_mod.launch_native_htop(spawn_new_terminal=False)
            elif choice in ("0", "q", "exit"):
                _stop_active_operations()
                print("Exiting...")
                sys.exit(0)
            else:
                print("Invalid choice. Please enter a number between 0 and 11.")
        except KeyboardInterrupt:
            _stop_active_operations()
            print("\nWindow closed therefore operation closed. Returning to Main Menu...")
            continue


if __name__ == "__main__":
    run_main_menu()
