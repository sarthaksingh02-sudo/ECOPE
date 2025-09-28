import sqlite3
import os
from datetime import datetime
from pathlib import Path

def find_database():
    """Find the ECOPE database file"""
    possible_locations = [
        "ecope.db",
        "src/ecope.db", 
        "instance/ecope.db",
        "database/ecope.db"
    ]
    
    print("🔍 Searching for database file...")
    for location in possible_locations:
        if os.path.exists(location):
            print(f"✅ Found database: {location}")
            return location
    
    print("❌ Database file not found in common locations")
    print("📂 Current directory contents:")
    for item in os.listdir("."):
        if item.endswith(".db") or os.path.isdir(item):
            print(f"   {item}")
    
    return None

def create_fresh_database():
    """Create a fresh database with proper schema"""
    print("🔄 Creating fresh database with name field...")
    
    try:
        # Import models to create tables
        import sys
        sys.path.append('src')
        from models import app, db
        
        with app.app_context():
            # Drop all tables and recreate
            db.drop_all()
            db.create_all()
            print("✅ Fresh database created with name field!")
            return True
            
    except Exception as e:
        print(f"❌ Failed to create fresh database: {e}")
        return False

def migrate_existing_database(db_path):
    """Add name field to existing Person table"""
    print(f"🔄 Migrating existing database: {db_path}")
    
    try:
        # Connect to database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Check if name column already exists
        cursor.execute("PRAGMA table_info(person)")
        columns = [column[1] for column in cursor.fetchall()]
        
        if 'name' in columns:
            print("✅ Name column already exists!")
            conn.close()
            return True
        
        # Add name column
        print("📝 Adding name column to person table...")
        cursor.execute("ALTER TABLE person ADD COLUMN name VARCHAR(100)")
        
        # Commit changes
        conn.commit()
        print("✅ Database migration completed successfully!")
        
        # Show current person count
        cursor.execute("SELECT COUNT(*) FROM person")
        person_count = cursor.fetchone()[0]
        print(f"📊 Database has {person_count} existing persons")
        
        conn.close()
        return True
        
    except Exception as e:
        print(f"❌ Migration failed: {e}")
        return False

def quick_fix_app():
    """Create a quick compatibility fix for the app"""
    fix_code = '''
# Quick compatibility fix - add this to the top of your app_with_face_recognition.py
# Right after the imports, before any model usage

def add_person_name_compatibility():
    """Add backward compatibility for Person.name attribute"""
    import sys
    sys.path.append('src')
    from models import Person
    
    # Check if name attribute exists in database
    try:
        # Try to create a test person to check schema
        with app.app_context():
            # Check if name column exists
            result = db.session.execute("PRAGMA table_info(person)")
            columns = [row[1] for row in result]
            
            if 'name' not in columns:
                # Add name column to database
                db.session.execute("ALTER TABLE person ADD COLUMN name VARCHAR(100)")
                db.session.commit()
                print("✅ Added name column to database")
    except Exception as e:
        print(f"⚠️ Could not add name column: {e}")
    
    # Add safe name property access
    if not hasattr(Person, '_original_getattribute'):
        Person._original_getattribute = Person.__getattribute__
        
        def safe_getattribute(self, name):
            if name == 'name':
                try:
                    return Person._original_getattribute(self, name)
                except AttributeError:
                    return None
            return Person._original_getattribute(self, name)
        
        Person.__getattribute__ = safe_getattribute
        print("✅ Added compatibility layer for Person.name")

# Call this function right after importing models
add_person_name_compatibility()
'''
    
    with open("compatibility_fix.py", "w") as f:
        f.write(fix_code)
    
    print("✅ Created compatibility_fix.py")
    print("📋 Copy the content of this file to the top of your app_with_face_recognition.py")

def main():
    print("🛠️ ECOPE Database Migration Tool - Enhanced")
    print("=" * 50)
    
    # Try to find existing database
    db_path = find_database()
    
    if db_path:
        # Migrate existing database
        if migrate_existing_database(db_path):
            print("\n🎉 Database migration successful!")
        else:
            print("\n❌ Migration failed!")
            print("💡 Trying alternative approach...")
            quick_fix_app()
    else:
        # No database found, ask user what to do
        print("\n🤔 No existing database found.")
        print("Options:")
        print("1. Create fresh database with proper schema")
        print("2. Create compatibility fix for existing app")
        
        choice = input("Enter choice (1 or 2): ").strip()
        
        if choice == "1":
            if create_fresh_database():
                print("\n🎉 Fresh database created!")
            else:
                print("\n❌ Failed to create database!")
        elif choice == "2":
            quick_fix_app()
        else:
            print("❌ Invalid choice")
    
    print("\n📋 Next steps:")
    print("1. If migration successful: Run python src/app_with_face_recognition.py")
    print("2. If migration failed: Use the compatibility fix approach")

if __name__ == "__main__":
    main()
