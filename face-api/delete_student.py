import csv
import os
import sys


def delete_student():
    base_path = os.path.dirname(__file__)
    training_path = os.path.join(base_path, 'TrainingImage')
    student_details_path = os.path.join(base_path, 'StudentDetails', 'StudentDetails.csv')
    
    print("=" * 50)
    print("DELETE STUDENT")
    print("=" * 50)
    
    print("\nCurrent students:")
    if os.path.isfile(student_details_path):
        with open(student_details_path, 'r') as csvFile:
            reader = csv.reader(csvFile)
            next(reader, None)  # Skip header
            students = []
            for row in reader:
                if len(row) >= 2:
                    students.append(row)
                    print(f"  ID: {row[0]}, Name: {row[1]}")
    
    if not students:
        print("\nNo students found!")
        return
    
    student_id = input("\nEnter the ID of the student to delete: ")
    
    student_found = False
    student_name = None
    
    # Remove from CSV
    if os.path.isfile(student_details_path):
        rows = []
        with open(student_details_path, 'r') as csvFile:
            reader = csv.reader(csvFile)
            for row in reader:
                if len(row) >= 2 and row[0] == student_id:
                    student_found = True
                    student_name = row[1]
                    print(f"\nFound student: ID={student_id}, Name={student_name}")
                else:
                    rows.append(row)
        
        if student_found:
            with open(student_details_path, 'w', newline='') as csvFile:
                writer = csv.writer(csvFile)
                writer.writerows(rows)
            print(f"Removed student {student_name} (ID: {student_id}) from StudentDetails.csv")
        else:
            print(f"\nNo student found with ID: {student_id}")
            return
    
    # Delete training images
    deleted_count = 0
    if os.path.exists(training_path):
        for filename in os.listdir(training_path):
            if filename.endswith('.jpg'):
                parts = filename.split('.')
                if len(parts) >= 2 and parts[1] == student_id:
                    file_path = os.path.join(training_path, filename)
                    os.remove(file_path)
                    deleted_count += 1
    
    print(f"Deleted {deleted_count} training images for {student_name}")
    
    print("\n" + "=" * 50)
    print("Student deleted successfully!")
    print("Don't forget to retrain the model!")
    print("Run: python train_simple.py")
    print("=" * 50)


if __name__ == "__main__":
    delete_student()
