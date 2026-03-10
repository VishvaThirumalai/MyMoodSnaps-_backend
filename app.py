from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from flask_jwt_extended import JWTManager, create_access_token, jwt_required, get_jwt_identity
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from datetime import datetime, timedelta
import os
import json
from config import Config
from image_processor import ImageProcessor
from text_analyzer import TextAnalyzer
from textblob import TextBlob

app = Flask(__name__)
app.config.from_object(Config)

# JWT Configuration - Set a fixed secret key
app.config['JWT_SECRET_KEY'] = 'your-super-secret-key-2024-change-this'
app.config['JWT_ACCESS_TOKEN_EXPIRES'] = timedelta(days=1)
app.config['JWT_TOKEN_LOCATION'] = ['headers']
app.config['JWT_HEADER_NAME'] = 'Authorization'
app.config['JWT_HEADER_TYPE'] = 'Bearer'

# Initialize extensions
CORS(app, origins=["http://localhost:3000"], supports_credentials=True)
jwt = JWTManager(app)
db = SQLAlchemy(app)

# Initialize processors (will be reinitialized with username per request)
image_processor = ImageProcessor()

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Database Models
class User(db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    profile_emoji = db.Column(db.String(10), default='😊')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    entries = db.relationship('Entry', backref='author', lazy=True)

class Entry(db.Model):
    __tablename__ = 'entries'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    title = db.Column(db.String(200))
    content = db.Column(db.Text, nullable=False)
    summary = db.Column(db.Text)
    mood = db.Column(db.String(50))
    mood_emoji = db.Column(db.String(10))
    entry_date = db.Column(db.Date, nullable=False)
    version = db.Column(db.Integer, default=1)
    parent_entry_id = db.Column(db.Integer, db.ForeignKey('entries.id'), nullable=True)
    is_merged = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    images = db.relationship('Image', backref='entry', lazy=True)
    timeline_events = db.relationship('TimelineEvent', backref='entry', lazy=True)

class Image(db.Model):
    __tablename__ = 'images'
    id = db.Column(db.Integer, primary_key=True)
    entry_id = db.Column(db.Integer, db.ForeignKey('entries.id'), nullable=False)
    image_path = db.Column(db.String(255), nullable=False)
    image_type = db.Column(db.Enum('story', 'selfie'), default='story')
    objects_detected = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class TimelineEvent(db.Model):
    __tablename__ = 'timeline_events'
    id = db.Column(db.Integer, primary_key=True)
    entry_id = db.Column(db.Integer, db.ForeignKey('entries.id'), nullable=False)
    event_time = db.Column(db.Time)
    event_description = db.Column(db.Text)
    event_type = db.Column(db.String(50))
    emotion = db.Column(db.String(50))
    people_involved = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class DailySummary(db.Model):
    __tablename__ = 'daily_summaries'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    entry_date = db.Column(db.Date, nullable=False)
    merged_content = db.Column(db.Text)
    merged_summary = db.Column(db.Text)
    overall_mood = db.Column(db.String(50))
    overall_mood_emoji = db.Column(db.String(10))
    timeline_data = db.Column(db.Text)
    people_mentioned = db.Column(db.Text)
    emotion_timeline = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    __table_args__ = (db.UniqueConstraint('user_id', 'entry_date', name='unique_user_date'),)

class People(db.Model):
    __tablename__ = 'people'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    name = db.Column(db.String(100), nullable=False)
    relationship = db.Column(db.String(50))
    mention_count = db.Column(db.Integer, default=1)
    first_mentioned = db.Column(db.Date)
    last_mentioned = db.Column(db.Date)
    sentiment_score = db.Column(db.Float, default=0)
    __table_args__ = (db.UniqueConstraint('user_id', 'name', name='unique_user_person'),)

# Helper function to check allowed file extensions
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# Serve uploaded files
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# Routes
@app.route('/api/register', methods=['POST'])
def register():
    try:
        data = request.get_json()
        
        # Check if user exists
        if User.query.filter_by(username=data['username']).first():
            return jsonify({'error': 'Username already exists'}), 400
        
        if User.query.filter_by(email=data['email']).first():
            return jsonify({'error': 'Email already exists'}), 400
        
        # Create new user
        hashed_password = generate_password_hash(data['password'])
        new_user = User(
            username=data['username'],
            email=data['email'],
            password_hash=hashed_password
        )
        
        db.session.add(new_user)
        db.session.commit()
        
        return jsonify({'message': 'User created successfully'}), 201
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@app.route('/api/login', methods=['POST'])
def login():
    try:
        data = request.get_json()
        user = User.query.filter_by(username=data['username']).first()
        
        if user and check_password_hash(user.password_hash, data['password']):
            access_token = create_access_token(
                identity=str(user.id),
                additional_claims={
                    'username': user.username,
                    'email': user.email
                }
            )
            
            return jsonify({
                'access_token': access_token,
                'user_id': user.id,
                'username': user.username,
                'profile_emoji': user.profile_emoji
            }), 200
        
        return jsonify({'error': 'Invalid credentials'}), 401
    except Exception as e:
        print(f"Login error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/entries', methods=['GET'])
@jwt_required()
def get_entries():
    try:
        current_user_id = get_jwt_identity()
        
        # Get date filter if provided
        date = request.args.get('date')
        if date:
            entry_date = datetime.strptime(date, '%Y-%m-%d').date()
            entries = Entry.query.filter_by(
                user_id=current_user_id, 
                entry_date=entry_date
            ).order_by(Entry.created_at).all()
        else:
            entries = Entry.query.filter_by(user_id=current_user_id).order_by(Entry.entry_date.desc(), Entry.created_at).all()
        
        result = []
        for entry in entries:
            # Get images for this entry
            images = []
            for img in entry.images:
                images.append({
                    'id': img.id,
                    'path': img.image_path,
                    'type': img.image_type,
                    'objects_detected': json.loads(img.objects_detected) if img.objects_detected else {}
                })
            
            # Get people mentioned
            people_mentioned = []
            for event in entry.timeline_events:
                if event.people_involved:
                    try:
                        people = json.loads(event.people_involved)
                        people_mentioned.extend(people)
                    except:
                        pass
            
            # Remove duplicates
            unique_people = []
            seen = set()
            for person in people_mentioned:
                if person not in seen:
                    seen.add(person)
                    unique_people.append(person)
            
            result.append({
                'id': entry.id,
                'title': entry.title,
                'summary': entry.summary,
                'mood': entry.mood,
                'mood_emoji': entry.mood_emoji,
                'entry_date': entry.entry_date.strftime('%Y-%m-%d'),
                'created_at': entry.created_at.strftime('%Y-%m-%d %H:%M:%S'),
                'image_count': len(entry.images),
                'version': entry.version,
                'is_merged': entry.is_merged,
                'images': images,
                'people_mentioned': unique_people
            })
        
        return jsonify(result), 200
    except Exception as e:
        print(f"Error in get_entries: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/debug/images/<int:entry_id>', methods=['GET'])
@jwt_required()
def debug_entry_images(entry_id):
    try:
        current_user_id = get_jwt_identity()
        entry = Entry.query.filter_by(id=entry_id, user_id=current_user_id).first()
        
        if not entry:
            return jsonify({'error': 'Entry not found'}), 404
        
        images = []
        upload_folder = app.config['UPLOAD_FOLDER']
        
        for img in entry.images:
            file_path = os.path.join(upload_folder, img.image_path)
            exists = os.path.exists(file_path)
            file_size = os.path.getsize(file_path) if exists else 0
            
            images.append({
                'id': img.id,
                'path': img.image_path,
                'type': img.image_type,
                'exists': exists,
                'size': file_size,
                'full_url': f'/uploads/{img.image_path}',
                'absolute_path': file_path
            })
        
        return jsonify({
            'entry_id': entry.id,
            'entry_title': entry.title,
            'upload_folder': upload_folder,
            'images': images
        }), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/dashboard/stats', methods=['GET'])
@jwt_required()
def get_dashboard_stats():
    try:
        current_user_id = get_jwt_identity()
        
        # Get entries for the last 7 days
        week_ago = datetime.now().date() - timedelta(days=7)
        entries = Entry.query.filter(
            Entry.user_id == current_user_id,
            Entry.entry_date >= week_ago
        ).all()
        
        # Calculate mood distribution
        mood_distribution = {}
        daily_moods = []
        
        for entry in entries:
            mood_distribution[entry.mood] = mood_distribution.get(entry.mood, 0) + 1
            daily_moods.append({
                'date': entry.entry_date.strftime('%Y-%m-%d'),
                'mood': entry.mood,
                'emoji': entry.mood_emoji
            })
        
        # Get entry count
        total_entries = Entry.query.filter_by(user_id=current_user_id).count()
        
        # Get recent entries
        recent_entries = Entry.query.filter_by(user_id=current_user_id)\
            .order_by(Entry.entry_date.desc(), Entry.created_at.desc())\
            .limit(5)\
            .all()
        
        recent = [{
            'id': e.id,
            'title': e.title,
            'summary': e.summary,
            'mood_emoji': e.mood_emoji,
            'entry_date': e.entry_date.strftime('%Y-%m-%d')
        } for e in recent_entries]
        
        stats = {
            'total_entries': total_entries,
            'week_entries': len(entries),
            'mood_distribution': mood_distribution,
            'daily_moods': daily_moods,
            'recent_entries': recent
        }
        
        return jsonify(stats), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/entries', methods=['POST'])
@jwt_required()
def create_entry():
    try:
        current_user_id = get_jwt_identity()
        data = request.form
        files = request.files.getlist('images')
        
        # Get username for person detection
        user = db.session.get(User, int(current_user_id))
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        # Check if entry exists for this date
        entry_date = datetime.strptime(data['entry_date'], '%Y-%m-%d').date()
        existing_entries = Entry.query.filter_by(
            user_id=current_user_id, 
            entry_date=entry_date
        ).order_by(Entry.created_at).all()
        
        # Initialize text analyzer with username
        text_analyzer = TextAnalyzer(user.username)
        
        # Create new entry
        new_entry = Entry(
            user_id=current_user_id,
            title=data.get('title', ''),
            content=data['content'],
            entry_date=entry_date,
            version=len(existing_entries) + 1
        )
        
        # Analyze text for this entry
        people_detected = text_analyzer.detect_people(new_entry.content)
        mood_analysis = text_analyzer.analyze_mood_with_context(new_entry.content, people_detected)
        summary = text_analyzer.summarize_text(new_entry.content)
        
        new_entry.mood = mood_analysis['mood']
        new_entry.mood_emoji = mood_analysis['emoji']
        new_entry.summary = summary
        
        db.session.add(new_entry)
        db.session.flush()
        
        # Update user profile emoji
        user.profile_emoji = mood_analysis['emoji']
        
        # Extract timeline events for this entry
        timeline_events = text_analyzer.extract_timeline_with_people(new_entry.content, people_detected)
        
        for event in timeline_events:
            timeline = TimelineEvent(
                entry_id=new_entry.id,
                event_description=event['description'],
                event_type=event['type'],
                emotion=event['emotion'],
                people_involved=json.dumps(event.get('people_involved', []))
            )
            
            if event['time'] != 'unknown':
                try:
                    if ':' in event['time']:
                        timeline.event_time = datetime.strptime(event['time'], '%I:%M %p').time()
                except:
                    pass
            
            db.session.add(timeline)
        
        # Process images
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(f"{current_user_id}_{new_entry.id}_{datetime.now().timestamp()}_{file.filename}")
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                image_type = 'selfie' if 'selfie' in file.filename.lower() else 'story'
                
                if image_type == 'selfie':
                    analysis = image_processor.analyze_selfie(filepath)
                else:
                    analysis = image_processor.extract_scene_info(filepath)
                
                image = Image(
                    entry_id=new_entry.id,
                    image_path=filename,
                    image_type=image_type,
                    objects_detected=json.dumps(analysis)
                )
                db.session.add(image)
        
        # Update people tracking
        for person in people_detected:
            existing_person = People.query.filter_by(
                user_id=current_user_id,
                name=person['name']
            ).first()
            
            if existing_person:
                existing_person.mention_count += 1
                existing_person.last_mentioned = entry_date
                person_sentiment = TextBlob(person.get('context', '')).sentiment.polarity
                existing_person.sentiment_score = (existing_person.sentiment_score + person_sentiment) / 2
            else:
                new_person = People(
                    user_id=current_user_id,
                    name=person['name'],
                    relationship=person.get('relationship', 'unknown'),
                    first_mentioned=entry_date,
                    last_mentioned=entry_date,
                    sentiment_score=TextBlob(person.get('context', '')).sentiment.polarity
                )
                db.session.add(new_person)
        
        # Check if we need to update daily summary
        if len(existing_entries) > 0:
            all_entries = existing_entries + [new_entry]
            entries_data = []
            
            for entry in all_entries:
                entry_timeline = TimelineEvent.query.filter_by(entry_id=entry.id).all()
                timeline_list = [{
                    'time': t.event_time.strftime('%H:%M') if t.event_time else 'unknown',
                    'description': t.event_description,
                    'type': t.event_type,
                    'emotion': t.emotion,
                    'people': json.loads(t.people_involved) if t.people_involved else []
                } for t in entry_timeline]
                
                entries_data.append({
                    'id': entry.id,
                    'content': entry.content,
                    'summary': entry.summary,
                    'mood': entry.mood,
                    'mood_emoji': entry.mood_emoji,
                    'created_at': entry.created_at,
                    'timeline': timeline_list,
                    'people_mentioned': people_detected
                })
            
            merged_data = text_analyzer.merge_entries(entries_data)
            
            daily_summary = DailySummary.query.filter_by(
                user_id=current_user_id,
                entry_date=entry_date
            ).first()
            
            if daily_summary:
                daily_summary.merged_content = merged_data['merged_content']
                daily_summary.merged_summary = merged_data['merged_summary']
                daily_summary.overall_mood = merged_data['overall_mood']
                daily_summary.overall_mood_emoji = merged_data['overall_mood_emoji']
                daily_summary.timeline_data = json.dumps(merged_data['timeline_data'])
                daily_summary.people_mentioned = json.dumps(merged_data['people_mentioned'])
                daily_summary.emotion_timeline = json.dumps(merged_data['emotion_timeline'])
            else:
                daily_summary = DailySummary(
                    user_id=current_user_id,
                    entry_date=entry_date,
                    merged_content=merged_data['merged_content'],
                    merged_summary=merged_data['merged_summary'],
                    overall_mood=merged_data['overall_mood'],
                    overall_mood_emoji=merged_data['overall_mood_emoji'],
                    timeline_data=json.dumps(merged_data['timeline_data']),
                    people_mentioned=json.dumps(merged_data['people_mentioned']),
                    emotion_timeline=json.dumps(merged_data['emotion_timeline'])
                )
                db.session.add(daily_summary)
            
            for entry in all_entries:
                entry.is_merged = True
        else:
            daily_summary = DailySummary(
                user_id=current_user_id,
                entry_date=entry_date,
                merged_content=new_entry.content,
                merged_summary=new_entry.summary,
                overall_mood=new_entry.mood,
                overall_mood_emoji=new_entry.mood_emoji,
                timeline_data=json.dumps([{
                    'time': new_entry.created_at.strftime('%H:%M'),
                    'summary': new_entry.summary,
                    'mood': new_entry.mood,
                    'emoji': new_entry.mood_emoji
                }]),
                people_mentioned=json.dumps(people_detected),
                emotion_timeline=json.dumps([{
                    'time': new_entry.created_at.strftime('%H:%M'),
                    'mood': new_entry.mood,
                    'emoji': new_entry.mood_emoji
                }])
            )
            db.session.add(daily_summary)
        
        db.session.commit()
        
        return jsonify({
            'message': 'Entry created successfully',
            'entry_id': new_entry.id,
            'mood': new_entry.mood,
            'mood_emoji': new_entry.mood_emoji,
            'is_merged': len(existing_entries) > 0,
            'version': new_entry.version
        }), 201
        
    except Exception as e:
        db.session.rollback()
        print(f"Error creating entry: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/entries/<int:entry_id>', methods=['GET'])
@jwt_required()
def get_entry(entry_id):
    try:
        current_user_id = get_jwt_identity()
        entry = Entry.query.filter_by(id=entry_id, user_id=current_user_id).first()
        
        if not entry:
            return jsonify({'error': 'Entry not found'}), 404
        
        # Get images
        images = []
        for img in entry.images:
            images.append({
                'id': img.id,
                'path': img.image_path,
                'type': img.image_type,
                'objects_detected': json.loads(img.objects_detected) if img.objects_detected else {}
            })
        
        # Get timeline events
        timeline = []
        for event in entry.timeline_events:
            timeline.append({
                'time': event.event_time.strftime('%H:%M') if event.event_time else 'unknown',
                'description': event.event_description,
                'type': event.event_type,
                'emotion': event.emotion,
                'people_involved': json.loads(event.people_involved) if event.people_involved else []
            })
        
        result = {
            'id': entry.id,
            'title': entry.title,
            'content': entry.content,
            'summary': entry.summary,
            'mood': entry.mood,
            'mood_emoji': entry.mood_emoji,
            'entry_date': entry.entry_date.strftime('%Y-%m-%d'),
            'created_at': entry.created_at.strftime('%Y-%m-%d %H:%M:%S'),
            'version': entry.version,
            'is_merged': entry.is_merged,
            'images': images,
            'timeline': timeline
        }
        
        return jsonify(result), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/entries/<int:entry_id>', methods=['PUT'])
@jwt_required()
def update_entry(entry_id):
    try:
        current_user_id = get_jwt_identity()
        entry = Entry.query.filter_by(id=entry_id, user_id=current_user_id).first()
        
        if not entry:
            return jsonify({'error': 'Entry not found'}), 404
        
        data = request.form
        files = request.files.getlist('new_images')
        images_to_delete = json.loads(data.get('images_to_delete', '[]'))
        
        # Update entry fields
        entry.title = data.get('title', entry.title)
        entry.content = data['content']
        entry.entry_date = datetime.strptime(data['entry_date'], '%Y-%m-%d').date()
        
        # Re-analyze text
        user = db.session.get(User, int(current_user_id))
        text_analyzer = TextAnalyzer(user.username)
        
        people_detected = text_analyzer.detect_people(entry.content)
        mood_analysis = text_analyzer.analyze_mood_with_context(entry.content, people_detected)
        summary = text_analyzer.summarize_text(entry.content)
        
        entry.mood = mood_analysis['mood']
        entry.mood_emoji = mood_analysis['emoji']
        entry.summary = summary
        
        # Delete images
        for image_id in images_to_delete:
            image = Image.query.get(image_id)
            if image and image.entry_id == entry.id:
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], image.image_path)
                if os.path.exists(file_path):
                    os.remove(file_path)
                db.session.delete(image)
        
        # Add new images
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(f"{current_user_id}_{entry.id}_{datetime.now().timestamp()}_{file.filename}")
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                image_type = 'selfie' if 'selfie' in file.filename.lower() else 'story'
                
                if image_type == 'selfie':
                    analysis = image_processor.analyze_selfie(filepath)
                else:
                    analysis = image_processor.extract_scene_info(filepath)
                
                image = Image(
                    entry_id=entry.id,
                    image_path=filename,
                    image_type=image_type,
                    objects_detected=json.dumps(analysis)
                )
                db.session.add(image)
        
        # Update timeline events
        TimelineEvent.query.filter_by(entry_id=entry.id).delete()
        
        timeline_events = text_analyzer.extract_timeline_with_people(entry.content, people_detected)
        for event in timeline_events:
            timeline = TimelineEvent(
                entry_id=entry.id,
                event_description=event['description'],
                event_type=event['type'],
                emotion=event['emotion'],
                people_involved=json.dumps(event.get('people_involved', []))
            )
            
            if event['time'] != 'unknown':
                try:
                    if ':' in event['time']:
                        timeline.event_time = datetime.strptime(event['time'], '%I:%M %p').time()
                except:
                    pass
            
            db.session.add(timeline)
        
        # Update daily summary if needed
        entry_date = entry.entry_date
        all_entries = Entry.query.filter_by(
            user_id=current_user_id,
            entry_date=entry_date
        ).order_by(Entry.created_at).all()
        
        if len(all_entries) > 0:
            entries_data = []
            for e in all_entries:
                entry_timeline = TimelineEvent.query.filter_by(entry_id=e.id).all()
                timeline_list = [{
                    'time': t.event_time.strftime('%H:%M') if t.event_time else 'unknown',
                    'description': t.event_description,
                    'type': t.event_type,
                    'emotion': t.emotion,
                    'people': json.loads(t.people_involved) if t.people_involved else []
                } for t in entry_timeline]
                
                entries_data.append({
                    'id': e.id,
                    'content': e.content,
                    'summary': e.summary,
                    'mood': e.mood,
                    'mood_emoji': e.mood_emoji,
                    'created_at': e.created_at,
                    'timeline': timeline_list,
                    'people_mentioned': people_detected
                })
            
            # Handle single entry case
            if len(entries_data) > 1:
                merged_data = text_analyzer.merge_entries(entries_data)
            else:
                merged_data = {
                    'merged_content': entries_data[0]['content'],
                    'merged_summary': entries_data[0]['summary'],
                    'overall_mood': entries_data[0]['mood'],
                    'overall_mood_emoji': entries_data[0]['mood_emoji'],
                    'timeline_data': [{
                        'time': entries_data[0]['created_at'].strftime('%H:%M') if hasattr(entries_data[0]['created_at'], 'strftime') else '12:00',
                        'summary': entries_data[0]['summary'],
                        'mood': entries_data[0]['mood'],
                        'emoji': entries_data[0]['mood_emoji']
                    }],
                    'people_mentioned': people_detected,
                    'emotion_timeline': [{
                        'time': entries_data[0]['created_at'].strftime('%H:%M') if hasattr(entries_data[0]['created_at'], 'strftime') else '12:00',
                        'mood': entries_data[0]['mood'],
                        'emoji': entries_data[0]['mood_emoji']
                    }]
                }
            
            daily_summary = DailySummary.query.filter_by(
                user_id=current_user_id,
                entry_date=entry_date
            ).first()
            
            if daily_summary:
                daily_summary.merged_content = merged_data['merged_content']
                daily_summary.merged_summary = merged_data['merged_summary']
                daily_summary.overall_mood = merged_data['overall_mood']
                daily_summary.overall_mood_emoji = merged_data['overall_mood_emoji']
                daily_summary.timeline_data = json.dumps(merged_data['timeline_data'])
                daily_summary.people_mentioned = json.dumps(merged_data['people_mentioned'])
                daily_summary.emotion_timeline = json.dumps(merged_data['emotion_timeline'])
            else:
                daily_summary = DailySummary(
                    user_id=current_user_id,
                    entry_date=entry_date,
                    merged_content=merged_data['merged_content'],
                    merged_summary=merged_data['merged_summary'],
                    overall_mood=merged_data['overall_mood'],
                    overall_mood_emoji=merged_data['overall_mood_emoji'],
                    timeline_data=json.dumps(merged_data['timeline_data']),
                    people_mentioned=json.dumps(merged_data['people_mentioned']),
                    emotion_timeline=json.dumps(merged_data['emotion_timeline'])
                )
                db.session.add(daily_summary)
        
        db.session.commit()
        
        return jsonify({
            'message': 'Entry updated successfully',
            'mood': entry.mood,
            'mood_emoji': entry.mood_emoji
        }), 200
        
    except Exception as e:
        db.session.rollback()
        print(f"Error updating entry: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/entries/<int:entry_id>', methods=['DELETE'])
@jwt_required()
def delete_entry(entry_id):
    try:
        current_user_id = get_jwt_identity()
        entry = Entry.query.filter_by(id=entry_id, user_id=current_user_id).first()
        
        if not entry:
            return jsonify({'error': 'Entry not found'}), 404
        
        entry_date = entry.entry_date
        
        # Delete image files
        for image in entry.images:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], image.image_path)
            if os.path.exists(file_path):
                os.remove(file_path)
        
        db.session.delete(entry)
        
        # Update daily summary after deletion
        remaining_entries = Entry.query.filter_by(
            user_id=current_user_id,
            entry_date=entry_date
        ).order_by(Entry.created_at).all()
        
        if len(remaining_entries) > 0:
            # Recreate daily summary with remaining entries
            user = db.session.get(User, int(current_user_id))
            text_analyzer = TextAnalyzer(user.username)
            
            entries_data = []
            for e in remaining_entries:
                entry_timeline = TimelineEvent.query.filter_by(entry_id=e.id).all()
                timeline_list = [{
                    'time': t.event_time.strftime('%H:%M') if t.event_time else 'unknown',
                    'description': t.event_description,
                    'type': t.event_type,
                    'emotion': t.emotion,
                    'people': json.loads(t.people_involved) if t.people_involved else []
                } for t in entry_timeline]
                
                entries_data.append({
                    'id': e.id,
                    'content': e.content,
                    'summary': e.summary,
                    'mood': e.mood,
                    'mood_emoji': e.mood_emoji,
                    'created_at': e.created_at,
                    'timeline': timeline_list,
                    'people_mentioned': []
                })
            
            # Handle single entry case
            if len(entries_data) > 1:
                merged_data = text_analyzer.merge_entries(entries_data)
            else:
                merged_data = {
                    'merged_content': entries_data[0]['content'],
                    'merged_summary': entries_data[0]['summary'],
                    'overall_mood': entries_data[0]['mood'],
                    'overall_mood_emoji': entries_data[0]['mood_emoji'],
                    'timeline_data': [{
                        'time': entries_data[0]['created_at'].strftime('%H:%M') if hasattr(entries_data[0]['created_at'], 'strftime') else '12:00',
                        'summary': entries_data[0]['summary'],
                        'mood': entries_data[0]['mood'],
                        'emoji': entries_data[0]['mood_emoji']
                    }],
                    'people_mentioned': [],
                    'emotion_timeline': [{
                        'time': entries_data[0]['created_at'].strftime('%H:%M') if hasattr(entries_data[0]['created_at'], 'strftime') else '12:00',
                        'mood': entries_data[0]['mood'],
                        'emoji': entries_data[0]['mood_emoji']
                    }]
                }
            
            daily_summary = DailySummary.query.filter_by(
                user_id=current_user_id,
                entry_date=entry_date
            ).first()
            
            if daily_summary:
                daily_summary.merged_content = merged_data['merged_content']
                daily_summary.merged_summary = merged_data['merged_summary']
                daily_summary.overall_mood = merged_data['overall_mood']
                daily_summary.overall_mood_emoji = merged_data['overall_mood_emoji']
                daily_summary.timeline_data = json.dumps(merged_data['timeline_data'])
                daily_summary.people_mentioned = json.dumps(merged_data['people_mentioned'])
                daily_summary.emotion_timeline = json.dumps(merged_data['emotion_timeline'])
            else:
                daily_summary = DailySummary(
                    user_id=current_user_id,
                    entry_date=entry_date,
                    merged_content=merged_data['merged_content'],
                    merged_summary=merged_data['merged_summary'],
                    overall_mood=merged_data['overall_mood'],
                    overall_mood_emoji=merged_data['overall_mood_emoji'],
                    timeline_data=json.dumps(merged_data['timeline_data']),
                    people_mentioned=json.dumps(merged_data['people_mentioned']),
                    emotion_timeline=json.dumps(merged_data['emotion_timeline'])
                )
                db.session.add(daily_summary)
        else:
            # No entries left for this day, delete daily summary
            daily_summary = DailySummary.query.filter_by(
                user_id=current_user_id,
                entry_date=entry_date
            ).first()
            if daily_summary:
                db.session.delete(daily_summary)
        
        db.session.commit()
        
        return jsonify({'message': 'Entry deleted successfully'}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@app.route('/api/daily-summary/<date>', methods=['GET'])
@jwt_required()
def get_daily_summary(date):
    try:
        current_user_id = get_jwt_identity()
        entry_date = datetime.strptime(date, '%Y-%m-%d').date()
        
        daily_summary = DailySummary.query.filter_by(
            user_id=current_user_id,
            entry_date=entry_date
        ).first()
        
        if daily_summary:
            return jsonify({
                'merged_content': daily_summary.merged_content,
                'merged_summary': daily_summary.merged_summary,
                'overall_mood': daily_summary.overall_mood,
                'overall_mood_emoji': daily_summary.overall_mood_emoji,
                'timeline_data': json.loads(daily_summary.timeline_data) if daily_summary.timeline_data else [],
                'people_mentioned': json.loads(daily_summary.people_mentioned) if daily_summary.people_mentioned else [],
                'emotion_timeline': json.loads(daily_summary.emotion_timeline) if daily_summary.emotion_timeline else []
            }), 200
        else:
            return jsonify({'error': 'No summary found'}), 404
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/people', methods=['GET'])
@jwt_required()
def get_people():
    try:
        current_user_id = get_jwt_identity()
        people = People.query.filter_by(user_id=current_user_id).order_by(People.mention_count.desc()).all()
        
        result = [{
            'id': p.id,
            'name': p.name,
            'relationship': p.relationship,
            'mention_count': p.mention_count,
            'first_mentioned': p.first_mentioned.strftime('%Y-%m-%d') if p.first_mentioned else None,
            'last_mentioned': p.last_mentioned.strftime('%Y-%m-%d') if p.last_mentioned else None,
            'sentiment_score': p.sentiment_score
        } for p in people]
        
        return jsonify(result), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=5000)